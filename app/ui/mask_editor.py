"""Paint the defect area of NG pictures.

One window for all NG pictures of a project: paint, press Next, paint.  A picture is saved whenever it
is left, so there is no save button to forget.  The left button paints, the wheel zooms, the right
button moves the picture.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QPainterPath, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from app.core.image_explorer import path_key
from app.core.mask_store import MaskStore, read_picture
from app.ui.action_layout import ActionLayout
from app.ui.charts import active_theme
from app.ui.styles import theme_colors

TOOL_BRUSH = "brush"
TOOL_ERASER = "eraser"
TOOL_OUTLINE = "outline"
TOOLS = (
    (TOOL_BRUSH, "Brush", "B"),
    (TOOL_OUTLINE, "Outline and Fill", "O"),
    (TOOL_ERASER, "Eraser", "E"),
)
UNDO_LIMIT = 60
MINIMUM_BRUSH, MAXIMUM_BRUSH = 1, 400
OVERLAY_OPACITY = 0.45


def _rgb_image(picture: np.ndarray) -> QImage:
    picture = np.ascontiguousarray(picture)
    return QImage(picture.data, picture.shape[1], picture.shape[0], picture.strides[0], QImage.Format.Format_RGB888).copy()


class MaskCanvas(QWidget):
    """The picture with its mask on top; the mask is kept in the picture's own pixels."""

    changed = Signal()
    brush_size_changed = Signal(int)

    def __init__(self) -> None:
        super().__init__()
        self._picture = QImage()
        self._mask = QImage()
        self._shown = QPixmap()
        self._shown_scale = 0.0
        self._message = ""
        self._scale = 1.0
        self._offset = QPointF()
        self._fitted = True
        self._tool = TOOL_BRUSH
        self._brush = 20
        self._undo: list[tuple[np.ndarray, tuple[int, int]]] = []
        self._redo: list[tuple[np.ndarray, tuple[int, int]]] = []
        self._last: QPointF | None = None
        self._outline: list[QPointF] = []
        self._drag: QPointF | None = None
        self._pointer: QPointF | None = None
        self.setMinimumSize(420, 320)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    # ---------------------------------------------------------------- content

    def set_picture(self, picture: np.ndarray | None, mask: np.ndarray | None = None, message: str = "") -> None:
        self._undo.clear()
        self._redo.clear()
        self._last, self._outline, self._drag = None, [], None
        self._message = message
        if picture is None:
            self._picture = self._mask = QImage()
        else:
            self._picture = _rgb_image(picture)
            self._mask = QImage(self._picture.size(), QImage.Format.Format_Grayscale8)
            self._mask.fill(0)
            if mask is not None:
                self._write(mask)
        self._shown = QPixmap()
        self.fit()

    def has_picture(self) -> bool:
        return not self._picture.isNull()

    def mask(self) -> np.ndarray:
        """Return the mask as an array that is ``True`` where the defect was painted."""
        view = np.frombuffer(self._mask.constBits(), np.uint8).reshape(self._mask.height(), self._mask.bytesPerLine())
        return view[:, : self._mask.width()] > 0

    def _write(self, mask: np.ndarray) -> None:
        view = np.frombuffer(self._mask.bits(), np.uint8).reshape(self._mask.height(), self._mask.bytesPerLine())
        view[:, : self._mask.width()] = np.where(mask, 255, 0)

    # ------------------------------------------------------------------ tools

    def tool(self) -> str:
        return self._tool

    def set_tool(self, tool: str) -> None:
        self._tool = tool
        self._outline = []
        self.update()

    def brush_size(self) -> int:
        return self._brush

    def set_brush_size(self, size: int) -> None:
        size = min(max(int(size), MINIMUM_BRUSH), MAXIMUM_BRUSH)
        if size != self._brush:
            self._brush = size
            self.brush_size_changed.emit(size)
            self.update()

    def _remember(self) -> None:
        mask = self.mask()
        self._undo.append((np.packbits(mask), mask.shape))
        del self._undo[:-UNDO_LIMIT]
        self._redo.clear()

    def can_undo(self) -> bool:
        return bool(self._undo)

    def can_redo(self) -> bool:
        return bool(self._redo)

    def _step(self, source: list, target: list) -> None:
        if not source or not self.has_picture():
            return
        mask = self.mask()
        target.append((np.packbits(mask), mask.shape))
        packed, shape = source.pop()
        self._write(np.unpackbits(packed, count=shape[0] * shape[1]).reshape(shape).astype(bool))
        self.update()
        self.changed.emit()

    def undo(self) -> None:
        self._step(self._undo, self._redo)

    def redo(self) -> None:
        self._step(self._redo, self._undo)

    def clear_mask(self) -> None:
        if self.has_picture() and self.mask().any():
            self._remember()
            self._mask.fill(0)
            self.update()
            self.changed.emit()

    # ------------------------------------------------------------------- view

    def fit(self) -> None:
        """Show the whole picture."""
        if self.has_picture():
            self._scale = min(self.width() / self._picture.width(), self.height() / self._picture.height())
            self._offset = QPointF(
                (self.width() - self._picture.width() * self._scale) / 2, (self.height() - self._picture.height() * self._scale) / 2
            )
        self._fitted = True
        self.update()

    def zoom(self, factor: float, center: QPointF | None = None) -> None:
        if not self.has_picture():
            return
        center = center or QPointF(self.width() / 2, self.height() / 2)
        smallest = min(self.width() / self._picture.width(), self.height() / self._picture.height(), 1.0) * 0.5
        scale = min(max(self._scale * factor, smallest), 40.0)
        spot = self.to_picture(center)
        self._scale = scale
        self._offset = QPointF(center.x() - spot.x() * scale, center.y() - spot.y() * scale)
        self._fitted = False
        self.update()

    def to_picture(self, point: QPointF) -> QPointF:
        return QPointF((point.x() - self._offset.x()) / self._scale, (point.y() - self._offset.y()) / self._scale)

    def to_screen(self, point: QPointF) -> QPointF:
        return QPointF(point.x() * self._scale + self._offset.x(), point.y() * self._scale + self._offset.y())

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt naming
        super().resizeEvent(event)
        if self._fitted:
            self.fit()

    # --------------------------------------------------------------- painting

    def _stroke(self, start: QPointF, end: QPointF) -> None:
        painter = QPainter(self._mask)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)  # a mask is black or white
        color = QColor(0, 0, 0) if self._tool == TOOL_ERASER else QColor(255, 255, 255)
        if start == end:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            radius = self._brush / 2
            if self._brush <= 1:
                painter.fillRect(QRect(int(start.x()), int(start.y()), 1, 1), color)
            else:
                painter.drawEllipse(start, radius, radius)
        else:
            painter.setPen(QPen(color, self._brush, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            painter.drawLine(start, end)
        painter.end()

    def _fill_outline(self) -> None:
        path = QPainterPath(self._outline[0])
        for point in self._outline[1:]:
            path.lineTo(point)
        path.closeSubpath()
        painter = QPainter(self._mask)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(255, 255, 255))
        path.setFillRule(Qt.FillRule.WindingFill)
        painter.drawPath(path)
        painter.end()

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if not self.has_picture():
            return
        if event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._drag = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif event.button() == Qt.MouseButton.LeftButton:
            point = self.to_picture(event.position())
            self._remember()
            self._last = point
            if self._tool == TOOL_OUTLINE:
                self._outline = [point]
            else:
                self._stroke(point, point)
            self.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt naming
        self._pointer = event.position()
        if self._drag is not None:
            self._offset += event.position() - self._drag
            self._drag = event.position()
            self._fitted = False
        elif self._last is not None:
            point = self.to_picture(event.position())
            if self._tool == TOOL_OUTLINE:
                self._outline.append(point)
            else:
                self._stroke(self._last, point)
            self._last = point
        self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._drag = None
            self.unsetCursor()
        elif event.button() == Qt.MouseButton.LeftButton and self._last is not None:
            self._last = None
            if self._tool == TOOL_OUTLINE:
                if len(self._outline) > 2:
                    self._fill_outline()
                self._outline = []
            self.changed.emit()
        self.update()

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt naming
        self._pointer = None
        self.update()
        super().leaveEvent(event)

    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt naming
        steps = (event.angleDelta().y() or event.angleDelta().x()) / 120
        if event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier):
            self.set_brush_size(round(self._brush * 1.15**steps) if abs(self._brush * (1.15**steps - 1)) >= 1 else self._brush + int(steps))
        else:
            self.zoom(1.2**steps, event.position())
        event.accept()

    def _picture_at_scale(self) -> QPixmap:
        """Return the picture shrunk once for the present zoom; painting then only copies it."""
        if self._shown.isNull() or self._shown_scale != self._scale:
            size = QSize(max(int(self._picture.width() * self._scale), 1), max(int(self._picture.height() * self._scale), 1))
            self._shown = QPixmap.fromImage(
                self._picture.scaled(size, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
            )
            self._shown_scale = self._scale
        return self._shown

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt naming
        colors = theme_colors(active_theme())
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(colors["placeholder"]))
        if not self.has_picture():
            painter.setPen(QColor(colors["muted_text"]))
            painter.drawText(self.rect().adjusted(20, 20, -20, -20), int(Qt.AlignmentFlag.AlignCenter) | int(Qt.TextFlag.TextWordWrap), self._message)
            painter.end()
            return
        target = QRectF(self._offset, self._picture.size().toSizeF() * self._scale)
        if self._scale < 1:
            painter.drawPixmap(target.toRect(), self._picture_at_scale())
        else:
            painter.drawImage(target, self._picture)
        self._paint_mask(painter, QColor(colors["series_ng"]))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if self._outline:
            path = QPainterPath(self.to_screen(self._outline[0]))
            for point in self._outline[1:]:
                path.lineTo(self.to_screen(point))
            painter.setPen(QPen(QColor(colors["selection_text"]), 2.0, Qt.PenStyle.DashLine))
            painter.drawPath(path)
        elif self._pointer is not None and self._drag is None and self._tool != TOOL_OUTLINE:
            # The brush as it will paint: dark and light, so that it is visible on every picture.
            radius = max(self._brush * self._scale / 2, 1.5)
            for color, width in ((QColor(0, 0, 0), 3.0), (QColor(255, 255, 255), 1.2)):
                painter.setPen(QPen(color, width))
                painter.drawEllipse(self._pointer, radius, radius)
        painter.end()

    def _paint_mask(self, painter: QPainter, color: QColor) -> None:
        """Tint the masked pixels of the visible part."""
        visible = QRectF(self.to_picture(QPointF(0, 0)), self.to_picture(QPointF(self.width(), self.height())))
        part = visible.toAlignedRect().intersected(self._mask.rect())
        if part.isEmpty():
            return
        corner, end = self.to_screen(QPointF(part.topLeft())), self.to_screen(QPointF(part.x() + part.width(), part.y() + part.height()))
        size = QSize(max(round(end.x() - corner.x()), 1), max(round(end.y() - corner.y()), 1))
        # At high zoom keep the picture's pixels and let the painter enlarge them.
        if size.width() > part.width():
            alpha = self._mask.copy(part)
        else:
            alpha = self._mask.copy(part).scaled(size, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
        tint = QImage(alpha.size(), QImage.Format.Format_ARGB32)
        tint.fill(color)
        tint.setAlphaChannel(alpha)
        painter.save()
        painter.setOpacity(OVERLAY_OPACITY)
        painter.drawImage(QRectF(corner, end), tint)
        painter.restore()


class MaskEditorDialog(QDialog):
    """Paint one NG picture after the other."""

    mask_saved = Signal(object)  # path of the picture

    def __init__(self, images: Sequence[Path], store: MaskStore, translate: Callable[[str], str], start: Path | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._images = list(images)
        self._store = store
        self._translate = translate
        self._row = -1
        self._dirty = False
        self.setWindowTitle(translate("Paint the Defect Area"))
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        tools = ActionLayout()
        self.tool_buttons: dict[str, QPushButton] = {}
        group = QButtonGroup(self)
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        for index, (tool, title, key) in enumerate(TOOLS):
            button = QPushButton(f"{translate(title)}  ({key})")
            button.setObjectName("HeaderToggle")
            button.setCheckable(True)
            button.setProperty("segment", ("first", "middle", "last")[index])
            button.clicked.connect(lambda _checked=False, selected=tool: self.set_tool(selected))
            QShortcut(QKeySequence(key), self, activated=button.click)
            group.addButton(button)
            row.addWidget(button)
            self.tool_buttons[tool] = button
        tools.addWidget(holder)
        size_holder = QWidget()
        size_row = QHBoxLayout(size_holder)
        size_row.setContentsMargins(6, 0, 6, 0)
        size_row.addWidget(QLabel(translate("Size")))
        self.size_slider = QSlider(Qt.Orientation.Horizontal)
        self.size_slider.setRange(MINIMUM_BRUSH, MAXIMUM_BRUSH)
        self.size_slider.setFixedWidth(170)
        self.size_label = QLabel("")
        self.size_label.setMinimumWidth(52)
        size_row.addWidget(self.size_slider)
        size_row.addWidget(self.size_label)
        tools.addWidget(size_holder)
        self.undo_button = QPushButton(translate("Undo"))
        self.redo_button = QPushButton(translate("Redo"))
        self.clear_button = QPushButton(translate("Clear All"))
        self.fit_button = QPushButton(translate("Show Whole Picture"))
        for button in (self.undo_button, self.redo_button, self.clear_button, self.fit_button):
            button.setAutoDefault(False)
            tools.addWidget(button)
        root.addLayout(tools)

        body = QHBoxLayout()
        body.setSpacing(12)
        self.image_list = QListWidget()
        self.image_list.setFixedWidth(230)
        self.image_list.setAccessibleName(translate("Defect images"))
        for path in self._images:
            item = QListWidgetItem(path.name)
            item.setToolTip(str(path))
            self.image_list.addItem(item)
        self.canvas = MaskCanvas()
        body.addWidget(self.image_list)
        body.addWidget(self.canvas, stretch=1)
        root.addLayout(body, stretch=1)

        self.help_label = QLabel(translate("Left button: paint.  Wheel: zoom.  Right button: move the picture.  Ctrl + wheel: brush size.  Every picture is saved when you leave it."))
        self.help_label.setObjectName("CardText")
        self.help_label.setWordWrap(True)
        root.addWidget(self.help_label)
        bottom = QHBoxLayout()
        self.status_label = QLabel("")
        self.status_label.setObjectName("ViewerStatus")
        self.status_label.setWordWrap(True)
        self.previous_button = QPushButton(translate("Previous"))
        self.next_button = QPushButton(translate("Next"))
        self.next_button.setObjectName("PrimaryButton")
        self.close_button = QPushButton(translate("Finish"))
        for button in (self.previous_button, self.next_button, self.close_button):
            button.setAutoDefault(False)
        bottom.addWidget(self.status_label, stretch=1)
        bottom.addWidget(self.previous_button)
        bottom.addWidget(self.next_button)
        bottom.addWidget(self.close_button)
        root.addLayout(bottom)

        self.size_slider.valueChanged.connect(self.canvas.set_brush_size)
        self.canvas.brush_size_changed.connect(self._show_size)
        self.canvas.changed.connect(self._mask_changed)
        self.undo_button.clicked.connect(self.canvas.undo)
        self.redo_button.clicked.connect(self.canvas.redo)
        self.clear_button.clicked.connect(self.canvas.clear_mask)
        self.fit_button.clicked.connect(self.canvas.fit)
        self.image_list.currentRowChanged.connect(self._show_row)
        self.previous_button.clicked.connect(lambda: self.image_list.setCurrentRow(self._row - 1))
        self.next_button.clicked.connect(lambda: self.image_list.setCurrentRow(self._row + 1))
        self.close_button.clicked.connect(self.accept)
        for sequence, action in (
            (QKeySequence.StandardKey.Undo, self.canvas.undo),
            (QKeySequence.StandardKey.Redo, self.canvas.redo),
            (QKeySequence(Qt.Key.Key_PageDown), self.next_button.click),
            (QKeySequence(Qt.Key.Key_PageUp), self.previous_button.click),
            (QKeySequence("["), lambda: self.canvas.set_brush_size(self.canvas.brush_size() - max(self.canvas.brush_size() // 8, 1))),
            (QKeySequence("]"), lambda: self.canvas.set_brush_size(self.canvas.brush_size() + max(self.canvas.brush_size() // 8, 1))),
        ):
            QShortcut(sequence, self, activated=action)

        self.set_tool(TOOL_BRUSH)
        self._mark_painted()
        first = next((index for index, path in enumerate(self._images) if start is not None and path_key(path) == path_key(start)), None)
        if first is None:
            first = next((index for index, path in enumerate(self._images) if store.find(path) is None), 0)
        self.resize(1240, 820)
        if self._images:
            self.image_list.setCurrentRow(first)
        else:
            self.canvas.set_picture(None, message=translate("There are no NG pictures yet."))
            self._update_buttons()

    # ------------------------------------------------------------------ state

    def current_image(self) -> Path | None:
        return self._images[self._row] if 0 <= self._row < len(self._images) else None

    def painted_count(self) -> int:
        return sum(self._store.find(path) is not None for path in self._images)

    def set_tool(self, tool: str) -> None:
        self.canvas.set_tool(tool)
        self.tool_buttons[tool].setChecked(True)
        self.size_slider.setEnabled(tool != TOOL_OUTLINE)

    def _show_size(self, size: int) -> None:
        self.size_slider.setValue(size)
        self.size_label.setText(f"{size} px")

    def _show_row(self, row: int) -> None:
        if row == self._row or not 0 <= row < len(self._images):
            return
        if not self.save_current():
            self.image_list.blockSignals(True)
            self.image_list.setCurrentRow(self._row)  # stay: what was painted is not saved yet
            self.image_list.blockSignals(False)
            return
        self._row = row
        path, message, mask = self._images[row], "", None
        try:
            picture = read_picture(path)
        except OSError:
            self.canvas.set_picture(None, message=self._translate("This image could not be read."))
        else:
            try:
                mask = self._store.load(path, (picture.shape[1], picture.shape[0]))
            except (OSError, ValueError) as error:
                message = f"{self._translate('The existing mask does not fit this picture. Painting makes a new one; the old file is kept as a backup.')} {error}"
            self.canvas.set_picture(picture, mask)
            # A brush that suits the picture: a hundredth of its longer side.
            if self.size_label.text() == "":
                self.canvas.set_brush_size(max(round(max(picture.shape[:2]) / 60), 3))
                self._show_size(self.canvas.brush_size())
        self._dirty = False
        self._show_status(message)
        self._update_buttons()

    def _mask_changed(self) -> None:
        self._dirty = True
        self._update_buttons()

    def save_current(self) -> bool:
        """Save the picture being left; returns ``False`` when that failed."""
        path = self.current_image()
        if path is None or not self._dirty or not self.canvas.has_picture():
            return True
        try:
            self._store.save(path, self.canvas.mask())
        except OSError as error:
            self._show_status(f"{self._translate('The mask could not be saved.')} {error}", "error")
            return False
        self._dirty = False
        self._mark_painted()
        self.mask_saved.emit(path)
        return True

    def _mark_painted(self) -> None:
        for index, path in enumerate(self._images):
            painted = self._store.find(path) is not None
            self.image_list.item(index).setText(f"{'✓' if painted else '   '}  {path.name}")

    def _show_status(self, extra: str = "", state: str = "") -> None:
        text = self._translate
        parts = [f"{text('Picture')} {self._row + 1} / {len(self._images)}", f"{text('With a mask')}: {self.painted_count()}"]
        self.status_label.setText("    ".join([*parts, extra] if extra else parts))
        if self.status_label.property("state") != state:
            self.status_label.setProperty("state", state)
            self.status_label.style().unpolish(self.status_label)
            self.status_label.style().polish(self.status_label)

    def _update_buttons(self) -> None:
        self.undo_button.setEnabled(self.canvas.can_undo())
        self.redo_button.setEnabled(self.canvas.can_redo())
        self.clear_button.setEnabled(self.canvas.has_picture() and bool(self.canvas.mask().any()))
        self.previous_button.setEnabled(self._row > 0)
        self.next_button.setEnabled(0 <= self._row < len(self._images) - 1)

    def done(self, result: int) -> None:  # noqa: D102 - every way out of the window ends here
        if self.save_current():
            super().done(result)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if self.save_current():
            super().closeEvent(event)
        else:
            event.ignore()
