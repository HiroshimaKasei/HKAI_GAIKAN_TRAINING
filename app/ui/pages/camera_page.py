"""Take OK and NG pictures with a camera and save them straight into the project.

Left the live picture with the two save buttons, right the camera's settings.  The camera is only
held while this page is on screen, and connecting never changes a setting of the camera.  With a
trained model the live picture can also be checked: every picture shown then carries the verdict and
the heat map the model gave for exactly this picture.

The page owns its camera thread (``app.camera.worker``) and saves the pictures.  What belongs to the
project (its folders, its image counts, opening the mask painter) and running the model
(``app.core.live_check``) is done by ``MainWindow``.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
import math
from pathlib import Path
from time import monotonic
from typing import Any

import numpy as np
from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, QRunnable, QSize, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QKeySequence, QPainter, QPen, QPixmap, QPolygonF, QShortcut, QTransform
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from app.camera import capture
from app.camera.base import (
    BACKEND_TITLES,
    KIND_ACTION,
    KIND_CHOICE,
    KIND_NUMBER,
    KIND_SWITCH,
    MAIN_SETTINGS,
    CameraInfo,
    CameraSetting,
    CameraState,
)
from app.camera.worker import CameraWorker, PictureChecker
from app.core.live_check import CheckedArea, LiveJudgement
from app.core.result_charts import format_number
from app.ui.action_layout import ActionLayout
from app.ui.charts import ScoreBar, active_theme
from app.ui.styles import theme_colors

RECOMMENDED_GOOD_IMAGES = 50
MINIMUM_GOOD_IMAGES = 4
STRIP_LENGTH = 40
STRIP_ICON = QSize(96, 64)
SLIDER_STEPS = 1000

NO_PROJECT = "Name the part first. The pictures are saved in a project with this name."
NO_CAMERA = "No camera was found. Connect one and press Search Again."
CONNECTING = "Connecting to the camera..."
SEARCHING = "Searching for cameras..."
CAMERA_OFF = "The live picture is stopped."
AUTOMATIC_HINT = (
    "Automatic functions are on: {names}. The brightness or colour can differ from picture to picture, and the "
    "model learns that too. Better: let the camera adjust once, then switch them off."
)
# Measured on the development PC (8 GB GPU, 32 GB memory): above this only the SuperADD models can be trained,
# and the time grows with the number of pixels. See "Which picture size" in the README.
LARGE_PICTURE_PIXELS = 1_600_000
LARGE_HINT = (
    "Large pictures ({size}): training takes long and needs much memory. If the defect is still clearly visible, "
    "choose a smaller picture size, for example {smaller}."
)
CHANGED_HINT = "Not the same as for the earlier pictures of this project: {names}. OK and NG pictures should be taken with the same settings."

WHOLE_PICTURE = (0.0, 0.0, 1.0, 1.0)
CHECK_TEXT_INTERVAL_SECONDS = 0.25  # numbers that change with every picture cannot be read
CHECK_NO_MODEL = "Train a model first. Then the live picture can be checked with it here."
CHECK_OFFER = "Check the live picture with the trained model: {model}"
CHECK_LOADING = "Loading the model... The verdict appears on the picture when it is ready."
CHECK_WRONG_SIZE = "This model needs pictures of {size}. Choose this picture size at the top; the check then starts by itself."


def _set_state(widget: QWidget, state: str) -> None:
    if widget.property("state") != state:
        widget.setProperty("state", state)
        widget.style().unpolish(widget)
        widget.style().polish(widget)


class LiveView(QWidget):
    """The live picture. A click shows that spot in real size to check the focus, another click everything."""

    view_changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._image = QImage()
        self._message = ""
        self._note = ""
        self._note_color = ""
        self._point: tuple[float, float] | None = None
        self._part = WHOLE_PICTURE
        self._judgement: LiveJudgement | None = None
        self._heat = QImage()
        self._heat_visible = True
        self._area: CheckedArea | None = None
        self._note_timer = QTimer(self)
        self._note_timer.setSingleShot(True)
        self._note_timer.timeout.connect(self._clear_note)
        self.setMinimumSize(340, 240)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_image(self, image: QImage) -> None:
        self._image = image
        self._message = ""
        self._part, self._judgement, self._heat = WHOLE_PICTURE, None, QImage()
        self.update()

    def set_checked_image(
        self, image: QImage, part: tuple[float, float, float, float], judgement: LiveJudgement, area: CheckedArea
    ) -> None:
        """Show a picture together with what the model said about it.

        ``part`` is the part of the camera's picture that ``image`` shows (left, top, width, height; 0..1).
        """
        self.set_image(image)
        self._part, self._judgement, self._area = part, judgement, area
        if judgement.heat_rgba is not None:
            rows, columns = judgement.heat_rgba.shape[:2]
            self._heat = QImage(judgement.heat_rgba.data, columns, rows, columns * 4, QImage.Format.Format_RGBA8888).copy()
        self.update()

    def judgement(self) -> LiveJudgement | None:
        """Return the verdict on the picture that is shown now."""
        return self._judgement

    def set_heat_visible(self, visible: bool) -> None:
        self._heat_visible = visible
        self.update()

    def clear(self, message: str) -> None:
        self.set_image(QImage())
        self._message = message
        self._point = None

    def image(self) -> QImage:
        return self._image

    def message(self) -> str:
        return self._message

    def point(self) -> tuple[float, float] | None:
        """Return the spot shown in real size (0..1 of the picture), or ``None`` for the whole picture."""
        return self._point

    def flash(self, note: str, color: str) -> None:
        """Confirm a saved picture right where the operator is looking."""
        self._note, self._note_color = note, color
        self._note_timer.start(1200)
        self.update()

    def note(self) -> str:
        return self._note

    def _clear_note(self) -> None:
        self._note = ""
        self.update()

    def _target(self) -> QRectF:
        size = self._image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        if self._point is not None or size.width() > self._image.width():
            size = self._image.size()  # never blown up: the operator should see what the camera sees
        return QRectF((self.width() - size.width()) / 2, (self.height() - size.height()) / 2, size.width(), size.height())

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if self._image.isNull() or event.button() != Qt.MouseButton.LeftButton:
            return
        if self._point is not None:
            self._point = None
        else:
            target = self._target()
            if not target.contains(event.position()):
                return
            self._point = (
                (event.position().x() - target.left()) / target.width(),
                (event.position().y() - target.top()) / target.height(),
            )
        self.view_changed.emit()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt naming
        super().resizeEvent(event)
        self.view_changed.emit()

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt naming
        colors = theme_colors(active_theme())
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(colors["placeholder"]))
        painter.drawRoundedRect(QRectF(self.rect()), 6, 6)
        if self._image.isNull():
            painter.setPen(QColor(colors["muted_text"]))
            painter.drawText(
                self.rect().adjusted(24, 24, -24, -24),
                int(Qt.AlignmentFlag.AlignCenter) | int(Qt.TextFlag.TextWordWrap),
                self._message,
            )
        else:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            painter.drawImage(self._target(), self._image)
            if self._judgement is not None and self._area is not None:
                self._paint_verdict(painter, colors)
        if self._note:
            font = QFont(self.font())
            font.setPixelSize(18)
            font.setBold(True)
            painter.setFont(font)
            width = painter.fontMetrics().horizontalAdvance(self._note) + 36
            plate = QRectF((self.width() - width) / 2, 16, width, 40)
            painter.setBrush(QColor(self._note_color))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(plate, 8, 8)
            painter.setPen(QColor(colors["selection_text"]))
            painter.drawText(plate, int(Qt.AlignmentFlag.AlignCenter), self._note)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(self._note_color), 4))
            painter.drawRoundedRect(QRectF(self.rect()).adjusted(2, 2, -2, -2), 6, 6)
        painter.end()

    def _checked_polygon(self) -> QPolygonF:
        """Return the inspected area in widget coordinates, also when only a part of the picture is shown."""
        target = self._target()
        left, top, width, height = self._part
        scale_x, scale_y = target.width() / width, target.height() / height
        return QPolygonF(
            [
                QPointF(target.left() + (x - left) * scale_x, target.top() + (y - top) * scale_y)
                for x, y in self._area.corners
            ]
        )

    def _paint_verdict(self, painter: QPainter, colors: dict[str, str]) -> None:
        polygon, target = self._checked_polygon(), self._target()
        painter.save()
        painter.setClipRect(target)
        if self._heat_visible and not self._heat.isNull():
            size = QRectF(self._heat.rect())
            corners = QPolygonF([size.topLeft(), size.topRight(), size.bottomRight(), size.bottomLeft()])
            placed = QTransform.quadToQuad(corners, polygon)
            if isinstance(placed, QTransform):
                painter.save()
                painter.setTransform(placed, True)
                painter.drawImage(QPointF(0, 0), self._heat)
                painter.restore()
        if self._area.is_part:
            painter.setPen(QPen(QColor(colors["accent"]), 1.5, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPolygon(polygon)
        painter.restore()

        color = QColor(colors["series_ng" if self._judgement.is_ng else "series_good"])
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(color, 4))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(2, 2, -2, -2), 6, 6)
        font = QFont(self.font())
        font.setPixelSize(30)
        font.setBold(True)
        painter.setFont(font)
        plate = QRectF(14, 14, 84, 48)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawRoundedRect(plate, 8, 8)
        painter.setPen(QColor(colors["window"]))
        painter.drawText(plate, int(Qt.AlignmentFlag.AlignCenter), "NG" if self._judgement.is_ng else "OK")


class SettingRow(QWidget):
    """One camera setting: its name and the control that fits its kind."""

    changed = Signal(str, object)

    def __init__(self, setting: CameraSetting, translate: Callable[[str], str]) -> None:
        super().__init__()
        self.setObjectName("CameraSettingRow")
        self.key = setting.key
        self.kind = setting.kind
        self._setting = setting
        self._translate = translate
        self._updating = False
        layout = QGridLayout(self)
        layout.setContentsMargins(0, 2, 0, 6)
        layout.setHorizontalSpacing(8)
        layout.setVerticalSpacing(3)
        layout.setColumnStretch(0, 1)
        self.title_label = QLabel()
        self.title_label.setWordWrap(True)
        self.slider: QSlider | None = None
        self.spin: QDoubleSpinBox | None = None
        self.combo: QComboBox | None = None
        self.check: QCheckBox | None = None
        self.button: QPushButton | None = None
        self.value_label: QLabel | None = None
        if setting.kind == KIND_NUMBER:
            self.spin = QDoubleSpinBox()
            self.spin.setKeyboardTracking(False)
            self.spin.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
            self.spin.setAlignment(Qt.AlignmentFlag.AlignRight)
            self.spin.setFixedWidth(126)
            self.slider = QSlider(Qt.Orientation.Horizontal)
            self.slider.setRange(0, SLIDER_STEPS)
            layout.addWidget(self.title_label, 0, 0)
            layout.addWidget(self.spin, 0, 1)
            layout.addWidget(self.slider, 1, 0, 1, 2)
            self.spin.valueChanged.connect(self._spin_changed)
            self.slider.valueChanged.connect(self._slider_changed)
            self.slider.installEventFilter(self)
            self.spin.installEventFilter(self)
        elif setting.kind == KIND_CHOICE:
            self.combo = QComboBox()
            self.combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            self.combo.setMinimumContentsLength(12)
            layout.addWidget(self.title_label, 0, 0)
            layout.addWidget(self.combo, 0, 1)
            self.combo.activated.connect(lambda _index: self._send(self.combo.currentData()))
            self.combo.installEventFilter(self)
        elif setting.kind == KIND_SWITCH:
            self.check = QCheckBox()
            layout.addWidget(self.title_label, 0, 0)
            layout.addWidget(self.check, 0, 1, alignment=Qt.AlignmentFlag.AlignRight)
            self.check.clicked.connect(self._send)
        elif setting.kind == KIND_ACTION:
            self.title_label.setVisible(False)
            self.button = QPushButton()
            layout.addWidget(self.button, 0, 0, 1, 2)
            self.button.clicked.connect(lambda: self._send(None))
        else:
            self.value_label = QLabel()
            self.value_label.setObjectName("CardText")
            self.value_label.setAlignment(Qt.AlignmentFlag.AlignRight)
            self.value_label.setWordWrap(True)
            layout.addWidget(self.title_label, 0, 0)
            layout.addWidget(self.value_label, 0, 1)
        self.show_setting(setting)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt naming
        # Turning the wheel over the list must scroll the list, not change a camera setting by accident.
        if event.type() == QEvent.Type.Wheel and not watched.hasFocus():
            event.ignore()
            return True
        return super().eventFilter(watched, event)

    def setting(self) -> CameraSetting:
        return self._setting

    def set_translator(self, translate: Callable[[str], str]) -> None:
        self._translate = translate
        self.show_setting(self._setting)

    def _send(self, value: Any) -> None:
        if self._updating:
            return
        if self._setting.confirm:
            text = self._translate
            answer = QMessageBox.question(self, text(self._setting.title), text(self._setting.confirm))
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.changed.emit(self.key, value)

    # A slider covers huge ranges (20 µs to 60 s): where the camera says so, equal steps multiply.
    def _to_slider(self, value: float) -> int:
        low, high = self._setting.minimum, self._setting.maximum
        if high <= low:
            return 0
        if self._setting.logarithmic and low > 0:
            return round(math.log(max(value, low) / low) / math.log(high / low) * SLIDER_STEPS)
        return round((value - low) / (high - low) * SLIDER_STEPS)

    def _from_slider(self, position: int) -> float:
        low, high = self._setting.minimum, self._setting.maximum
        if self._setting.logarithmic and low > 0:
            return low * (high / low) ** (position / SLIDER_STEPS)
        return low + (high - low) * position / SLIDER_STEPS

    def _slider_changed(self, position: int) -> None:
        if self._updating:
            return
        value = self._from_slider(position)
        self._updating = True
        self.spin.setValue(value)
        self._updating = False
        self._send(value)

    def _spin_changed(self, value: float) -> None:
        if self._updating:
            return
        self._updating = True
        self.slider.setValue(self._to_slider(value))
        self._updating = False
        self._send(value)

    def show_setting(self, setting: CameraSetting) -> None:
        """Show the camera's present value, but never under the operator's hands."""
        self._setting = setting
        text = self._translate
        title = text(setting.title)
        self._updating = True
        self.title_label.setText(title)
        self.setToolTip(text(setting.description) if setting.description else "")
        if self.spin is not None and self.slider is not None:
            if not self.slider.isSliderDown():
                span = setting.maximum - setting.minimum
                decimals = 0 if setting.whole_numbers else (0 if span >= 5000 else 1 if span >= 100 else 2 if span >= 5 else 3)
                self.spin.setDecimals(decimals)
                self.spin.setRange(setting.minimum, setting.maximum)
                self.spin.setSingleStep(max(setting.step, span / 100 if not setting.whole_numbers else 1))
                self.spin.setSuffix(f" {setting.unit.replace('us', 'µs')}" if setting.unit else "")
                if not (self.spin.hasFocus() and self.spin.lineEdit().isModified()):
                    self.spin.setValue(float(setting.value))
                self.slider.setValue(self._to_slider(float(setting.value)))
            for widget in (self.spin, self.slider):
                widget.setEnabled(setting.writable)
        elif self.combo is not None:
            if [self.combo.itemData(index) for index in range(self.combo.count())] != [value for value, _title in setting.choices]:
                self.combo.clear()
                for value, choice_title in setting.choices:
                    self.combo.addItem(text(choice_title), value)
            for index, (_value, choice_title) in enumerate(setting.choices):
                self.combo.setItemText(index, text(choice_title))
            self.combo.setCurrentIndex(self.combo.findData(setting.value))
            self.combo.setEnabled(setting.writable)
        elif self.check is not None:
            self.check.setChecked(bool(setting.value))
            self.check.setEnabled(setting.writable)
        elif self.button is not None:
            self.button.setText(title)
            self.button.setEnabled(setting.writable)
        elif self.value_label is not None:
            self.value_label.setText(str(setting.value))
        self._updating = False


class SettingsPanel(QWidget):
    """The camera's settings: the important ones first, everything else behind a button with a search."""

    changed = Signal(str, object)

    def __init__(self) -> None:
        super().__init__()
        self._translate: Callable[[str], str] = lambda text: text
        self._settings: tuple[CameraSetting, ...] = ()
        self._language = ""
        self.rows: dict[str, SettingRow] = {}
        self._group_labels: dict[str, QLabel] = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.main_area = QWidget()
        self.main_area.setObjectName("CameraSettingsArea")
        self.main_layout = QVBoxLayout(self.main_area)
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self.main_layout.setSpacing(2)
        layout.addWidget(self.main_area)
        self.more_button = QPushButton("More Settings")
        self.more_button.setCheckable(True)
        layout.addWidget(self.more_button)
        self.more_area = QWidget()
        self.more_area.setObjectName("CameraSettingsArea")
        self.more_layout = QVBoxLayout(self.more_area)
        self.more_layout.setContentsMargins(0, 0, 0, 0)
        self.more_layout.setSpacing(2)
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Search settings")
        self.search_edit.setClearButtonEnabled(True)
        self.expert_check = QCheckBox("Show expert settings")
        self.more_layout.addWidget(self.search_edit)
        self.more_layout.addWidget(self.expert_check)
        self.more_area.setVisible(False)
        layout.addWidget(self.more_area)
        layout.addStretch(1)
        self.more_button.toggled.connect(self.more_area.setVisible)
        self.search_edit.textChanged.connect(self._filter)
        self.expert_check.toggled.connect(self._filter)

    def set_translator(self, translate: Callable[[str], str]) -> None:
        self._translate = translate
        self.retranslate()

    def retranslate(self) -> None:
        """Write the names again after a language change.

        The controls are kept: the window refreshes its texts at many occasions, also while somebody
        is adjusting a value here.
        """
        language = self._translate("Camera Settings")
        if language == self._language:
            return
        self._language = language
        for row in self.rows.values():
            row.set_translator(self._translate)
        for group, label in self._group_labels.items():
            label.setText(self._translate(group))
        self._filter()

    def set_settings(self, settings: tuple[CameraSetting, ...]) -> None:
        same = [(item.key, item.kind) for item in settings] == [(item.key, item.kind) for item in self._settings]
        self._settings = settings
        if not same or not self.rows:
            self._rebuild()
            return
        for setting in settings:
            self.rows[setting.key].show_setting(setting)

    def _rebuild(self) -> None:
        for widget in [*self.rows.values(), *self._group_labels.values()]:
            widget.setParent(None)
            widget.deleteLater()
        self.rows, self._group_labels = {}, {}
        order = {key: position for position, key in enumerate(MAIN_SETTINGS)}
        for setting in sorted((item for item in self._settings if item.is_main), key=lambda item: order[item.key]):
            self.main_layout.addWidget(self._row(setting))
        groups: dict[str, list[CameraSetting]] = {}
        for setting in self._settings:
            if not setting.is_main:
                groups.setdefault(setting.group, []).append(setting)
        for group, items in groups.items():
            label = QLabel(self._translate(group))
            label.setObjectName("CardTitle")
            self._group_labels[group] = label
            self.more_layout.addWidget(label)
            for setting in items:
                self.more_layout.addWidget(self._row(setting))
        self.more_button.setVisible(bool(groups))
        self._filter()

    def _row(self, setting: CameraSetting) -> SettingRow:
        row = SettingRow(setting, self._translate)
        row.changed.connect(self.changed)
        self.rows[setting.key] = row
        return row

    def _filter(self, *_args: object) -> None:
        needle = self.search_edit.text().strip().casefold()
        shown_groups = set()
        for row in self.rows.values():
            setting = row.setting()
            if setting.is_main:
                continue
            names = f"{setting.title} {self._translate(setting.title)} {setting.key} {setting.group}".casefold()
            visible = (self.expert_check.isChecked() or not setting.expert) and needle in names
            row.setVisible(visible)
            if visible:
                shown_groups.add(setting.group)
        for group, label in self._group_labels.items():
            label.setVisible(group in shown_groups)


class _SaveSignals(QObject):
    saved = Signal(str, object, QImage)  # kind, path, small picture
    failed = Signal(str)


class _SaveTask(QRunnable):
    """Write one picture off the window's thread: a 6-megapixel PNG takes a noticeable moment."""

    def __init__(self, folder: Path, kind: str, picture: np.ndarray, session: str, camera: str, signals: _SaveSignals) -> None:
        super().__init__()
        self._arguments = (folder, kind, picture)
        self._session, self._camera, self._signals = session, camera, signals

    def run(self) -> None:  # noqa: D102 - Qt override
        import cv2

        folder, kind, picture = self._arguments
        path = None
        try:
            path = capture.save_picture(folder, kind, picture)
            capture.note_capture(path, self._session, self._camera)
        except (OSError, ValueError) as error:
            if path is not None:
                # Without its row in the metadata this picture would stop the training of the whole folder.
                path.unlink(missing_ok=True)
            self._signals.failed.emit(str(error))
            return
        rows, columns = picture.shape[:2]
        factor = min(STRIP_ICON.width() * 2 / columns, STRIP_ICON.height() * 2 / rows, 1.0)
        small = np.ascontiguousarray(
            cv2.resize(picture, (max(int(columns * factor), 1), max(int(rows * factor), 1)), interpolation=cv2.INTER_AREA)
        )
        image = QImage(small.data, small.shape[1], small.shape[0], small.strides[0], QImage.Format.Format_BGR888).copy()
        self._signals.saved.emit(kind, path, image)


class CameraPage(QWidget):
    """Live picture, camera settings and the two buttons that fill the project with images."""

    create_project_requested = Signal(str)
    picture_saved = Signal(str, object)  # "ok" / "ng", path
    picture_deleted = Signal(str, object)
    paint_requested = Signal(object)  # path of an NG picture
    train_requested = Signal()
    page_shown = Signal()
    check_start_requested = Signal()
    check_stop_requested = Signal()
    check_picture_ready = Signal(int)  # the page waits for the verdict on the picture with this number
    _settings_stored = Signal(object)  # from the camera's thread: project folder

    def __init__(self) -> None:
        super().__init__()
        self._settings_stored.connect(self._read_stored_settings)
        self._translate: Callable[[str], str] = lambda text: text
        self.worker_factory: Callable[[QObject], CameraWorker] = CameraWorker
        # Only the real program looks for cameras by itself; a test window must never take one.
        self.cameras_enabled = False
        self.worker: CameraWorker | None = None
        self._cameras: list[CameraInfo] = []
        self._state: CameraState | None = None
        self._shown_formats: object = None
        self._wanted = ""
        self._folders: dict[str, Path] = {}
        self._counts = {capture.OK: 0, capture.NG: 0}
        self._project_root: Path | None = None
        self._project_name = ""
        self._earlier: dict[str, Any] | None = None
        self._message = ""
        self._status = CAMERA_OFF
        # The check of the live picture with a trained model.
        self._check_model = ""
        self._check_state = "off"  # "off", "loading", "running"
        self._check_note: tuple[str, dict[str, str], str] | None = None  # sentence, values, state
        self._check_area: CheckedArea | None = None
        self._check_device = ""
        self._check_rate = 0.0
        self._check_when_ready = False  # start as soon as the camera delivers what the model needs
        self._held: tuple[QImage, tuple[float, float, float, float], float] | None = None
        self._check_text_time = 0.0
        self._session = f"camera-{datetime.now():%Y%m%d-%H%M%S}"
        self._saving = QThreadPool(self)
        self._saving.setMaxThreadCount(1)
        self._save_signals = _SaveSignals(self)
        self._save_signals.saved.connect(self._picture_was_saved)
        self._save_signals.failed.connect(self._saving_failed)

        root = QVBoxLayout(self)
        root.setContentsMargins(28, 20, 28, 20)
        root.setSpacing(12)

        self.project_card = QFrame()
        self.project_card.setObjectName("Card")
        project_layout = QVBoxLayout(self.project_card)
        self.project_hint = QLabel(NO_PROJECT)
        self.project_hint.setWordWrap(True)
        self.project_name_edit = QLineEdit()
        self.project_name_edit.setPlaceholderText("Part name")
        self.project_name_edit.setMinimumWidth(220)
        self.create_project_button = QPushButton("Create Project")
        self.create_project_button.setObjectName("PrimaryButton")
        self.create_project_button.setEnabled(False)
        name_row = QHBoxLayout()
        name_row.addWidget(self.project_name_edit)
        name_row.addWidget(self.create_project_button)
        name_row.addStretch(1)
        project_layout.addWidget(self.project_hint)
        project_layout.addLayout(name_row)
        root.addWidget(self.project_card)

        top = ActionLayout()
        self.camera_combo = QComboBox()
        self.camera_combo.setMinimumWidth(330)
        self.camera_combo.setAccessibleName("Camera")
        self.search_button = QPushButton("Search Again")
        self.format_combo = QComboBox()
        self.format_combo.setMinimumWidth(230)
        self.format_combo.setAccessibleName("Picture size")
        self.live_button = QPushButton("Start Live View")
        self.live_button.setObjectName("PrimaryButton")
        top.addWidget(self._field("Connected camera", self.camera_combo))
        top.addWidget(self.search_button)
        top.addWidget(self._field("Picture size", self.format_combo))
        top.addWidget(self.live_button)
        root.addLayout(top)

        self.hint_label = QLabel("")
        self.hint_label.setObjectName("CheckBanner")
        self.hint_label.setWordWrap(True)
        self.restore_button = QPushButton("Use the Earlier Settings")
        hint_row = QHBoxLayout()
        hint_row.addWidget(self.hint_label, stretch=1)
        hint_row.addWidget(self.restore_button)
        self.hint_area = QWidget()
        self.hint_area.setLayout(hint_row)
        hint_row.setContentsMargins(0, 0, 0, 0)
        root.addWidget(self.hint_area)

        body = QHBoxLayout()
        body.setSpacing(14)
        left = QVBoxLayout()
        left.setSpacing(10)
        self.live_view = LiveView()
        left.addWidget(self.live_view, stretch=1)
        self.info_label = QLabel("")
        self.info_label.setObjectName("CardText")
        left.addWidget(self.info_label)
        left.addWidget(self._build_check_card())
        buttons = QGridLayout()
        buttons.setHorizontalSpacing(12)
        buttons.setVerticalSpacing(4)
        self.ok_button = QPushButton()
        self.ok_button.setObjectName("CaptureOkButton")
        self.ng_button = QPushButton()
        self.ng_button.setObjectName("CaptureNgButton")
        self.ok_count_label = QLabel("")
        self.ng_count_label = QLabel("")
        for column, (button, label) in enumerate(((self.ok_button, self.ok_count_label), (self.ng_button, self.ng_count_label))):
            button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            label.setObjectName("CardText")
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setWordWrap(True)
            buttons.addWidget(button, 0, column)
            buttons.addWidget(label, 1, column)
            buttons.setColumnStretch(column, 1)
        left.addLayout(buttons)

        self.strip = QListWidget()
        self.strip.setObjectName("ExplorerList")
        self.strip.setViewMode(QListWidget.ViewMode.IconMode)
        self.strip.setFlow(QListWidget.Flow.LeftToRight)
        self.strip.setWrapping(False)
        self.strip.setMovement(QListWidget.Movement.Static)
        self.strip.setIconSize(STRIP_ICON)
        self.strip.setFixedHeight(STRIP_ICON.height() + 42)
        self.strip.setHorizontalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.strip.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.strip.setAccessibleName("Pictures taken now")
        left.addWidget(self.strip)
        actions = ActionLayout()
        self.delete_button = QPushButton("Delete Picture")
        self.paint_button = QPushButton("Paint Defect Area")
        self.train_button = QPushButton("Train with These Images")
        actions.addWidget(self.delete_button)
        actions.addWidget(self.paint_button)
        actions.addWidget(self.train_button)
        left.addLayout(actions)
        body.addLayout(left, stretch=1)

        self.settings_panel = SettingsPanel()
        self.settings_scroll = QScrollArea()
        self.settings_scroll.setWidgetResizable(True)
        self.settings_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.settings_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.settings_scroll.setObjectName("CameraSettingsScroll")
        self.settings_panel.setObjectName("CameraSettingsPanel")
        self.settings_scroll.setWidget(self.settings_panel)
        settings_card = QFrame()
        settings_card.setObjectName("Card")
        settings_card.setFixedWidth(336)
        settings_layout = QVBoxLayout(settings_card)
        settings_title = QLabel("Camera Settings")
        settings_title.setObjectName("CardTitle")
        self.settings_empty_label = QLabel("The settings appear when a camera is connected.")
        self.settings_empty_label.setObjectName("CardText")
        self.settings_empty_label.setWordWrap(True)
        settings_layout.addWidget(settings_title)
        settings_layout.addWidget(self.settings_empty_label)
        settings_layout.addWidget(self.settings_scroll, stretch=1)
        body.addWidget(settings_card)
        root.addLayout(body, stretch=1)

        self.project_name_edit.textChanged.connect(lambda name: self.create_project_button.setEnabled(bool(name.strip())))
        self.project_name_edit.returnPressed.connect(self.create_project_button.click)
        self.create_project_button.clicked.connect(lambda: self.create_project_requested.emit(self.project_name_edit.text().strip()))
        self.search_button.clicked.connect(self.search)
        self.camera_combo.activated.connect(lambda _index: self._camera_chosen())
        self.format_combo.activated.connect(lambda _index: self.worker and self.worker.set_format(self.format_combo.currentData()))
        self.live_button.clicked.connect(self._toggle_live)
        self.settings_panel.changed.connect(lambda key, value: self.worker and self.worker.set_setting(key, value))
        self.restore_button.clicked.connect(self._restore_earlier)
        self.live_view.view_changed.connect(self._send_view)
        self.ok_button.clicked.connect(lambda: self.take_picture(capture.OK))
        self.ng_button.clicked.connect(lambda: self.take_picture(capture.NG))
        for key, button in ((Qt.Key.Key_F8, self.ok_button), (Qt.Key.Key_F9, self.ng_button)):
            QShortcut(QKeySequence(key), self, activated=button.click)
        self.strip.currentItemChanged.connect(lambda _now, _before: self._update_actions())
        self.strip.itemDoubleClicked.connect(lambda _item: self.paint_button.isEnabled() and self.paint_button.click())
        self.delete_button.clicked.connect(self._delete_current)
        self.paint_button.clicked.connect(self._paint_current)
        self.train_button.clicked.connect(self.train_requested)
        self.retranslate()

    def _build_check_card(self) -> QWidget:
        """One line below the picture: is there a model, what does it do, and the button for it."""
        self.check_card = QFrame()
        self.check_card.setObjectName("Card")
        layout = QVBoxLayout(self.check_card)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(6)
        first = QHBoxLayout()
        first.setSpacing(10)
        self.check_label = QLabel("")
        self.check_label.setObjectName("ViewerStatus")
        self.check_label.setWordWrap(True)
        self.check_label.setMinimumHeight(self.check_label.fontMetrics().height() + 4)
        self.check_button = QPushButton("")
        first.addWidget(self.check_label, stretch=1)
        first.addWidget(self.check_button)
        layout.addLayout(first)
        self.score_area = QWidget()
        second = QHBoxLayout(self.score_area)
        second.setContentsMargins(0, 0, 0, 0)
        second.setSpacing(12)
        self.score_label = QLabel("")
        self.score_bar = ScoreBar()
        self.heat_check = QCheckBox("Show heat map")
        self.heat_check.setChecked(True)
        second.addWidget(self.score_label)
        second.addWidget(self.score_bar, stretch=1)
        second.addWidget(self.heat_check)
        self.score_area.setVisible(False)
        layout.addWidget(self.score_area)
        self.check_button.clicked.connect(self._toggle_check)
        self.heat_check.toggled.connect(self.live_view.set_heat_visible)
        return self.check_card

    @staticmethod
    def _field(caption: str, widget: QWidget) -> QWidget:
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 6, 0)
        row.setSpacing(8)
        row.addWidget(QLabel(caption))
        row.addWidget(widget)
        return holder

    # ------------------------------------------------------------ translation

    def set_translator(self, translate: Callable[[str], str]) -> None:
        self._translate = translate
        self.settings_panel.set_translator(translate)
        self.retranslate()

    def retranslate(self) -> None:
        text = self._translate
        self.ok_button.setText(text("Save as OK   (F8)"))
        self.ng_button.setText(text("Save as NG   (F9)"))
        self.settings_panel.retranslate()
        self._show_formats()
        self._show_counts()
        self._show_hint()
        self._show_status()
        self._show_check()

    # ---------------------------------------------------------------- project

    def set_project(self, root: Path | None, name: str = "", folders: dict[str, Path] | None = None, counts: dict[str, int] | None = None) -> None:
        """Tell where the pictures go; ``None`` when no project is open."""
        if root != self._project_root:
            self.stop_check()
            self.strip.clear()
            self._session = f"camera-{datetime.now():%Y%m%d-%H%M%S}"
        self._project_root, self._project_name = root, name
        self._folders = dict(folders or {})
        self._counts = {capture.OK: 0, capture.NG: 0, **(counts or {})}
        self._earlier = capture.read_settings(root) if root is not None else None
        self.project_card.setVisible(root is None)
        self._show_counts()
        self._show_hint()
        self._update_actions()

    def counts(self) -> dict[str, int]:
        return dict(self._counts)

    def _show_counts(self) -> None:
        text, good = self._translate, self._counts[capture.OK]
        if self._project_root is None:
            self.ok_count_label.setText("")
            self.ng_count_label.setText("")
            return
        if good < MINIMUM_GOOD_IMAGES:
            advice = text("at least 4 are needed")
        elif good < RECOMMENDED_GOOD_IMAGES:
            advice = text("50 or more are recommended")
        else:
            advice = text("enough to train")
        self.ok_count_label.setText(f"{text('Good images')}: {good}  ({advice})")
        self.ng_count_label.setText(f"{text('Defect images')}: {self._counts[capture.NG]}  ({text('optional, but needed to measure detection')})")
        for kind, label in ((capture.OK, self.ok_count_label), (capture.NG, self.ng_count_label)):
            label.setToolTip(str(self._folders.get(kind, "")))

    # ----------------------------------------------------------------- camera

    def _ensure_worker(self) -> CameraWorker:
        if self.worker is None:
            worker = self.worker = self.worker_factory(self)
            worker.cameras_found.connect(self._cameras_were_found)
            worker.opened.connect(self._camera_opened)
            worker.closed.connect(self._camera_closed)
            worker.failed.connect(self._camera_failed)
            worker.state_changed.connect(self._camera_changed)
            worker.message.connect(self._camera_message)
            worker.preview.connect(self._show_preview)
            worker.captured.connect(self._picture_arrived)
            worker.restored.connect(self._settings_restored)
            worker.taken_for_check.connect(self._picture_taken_for_check)
        return self.worker

    def is_live(self) -> bool:
        return self._state is not None

    def showEvent(self, event) -> None:  # noqa: N802 - Qt naming
        super().showEvent(event)
        self.page_shown.emit()
        if self.cameras_enabled and self._state is None:
            self.search()

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt naming
        """Leaving the page gives the camera back, so that other programs can use it."""
        super().hideEvent(event)
        if self.window().isMinimized():
            return
        self.stop_check()
        self._check_note = None
        if self.worker is not None:
            self.worker.close_camera()

    def search(self) -> None:
        """Look for cameras and connect to the one used last, or the first one."""
        self._status = SEARCHING
        self._message = ""
        self._show_status()
        self.search_button.setEnabled(False)
        self._ensure_worker().search()

    def _cameras_were_found(self, cameras: list[CameraInfo], problems: list[str]) -> None:
        self.search_button.setEnabled(True)
        self._cameras = cameras
        self.camera_combo.clear()
        for info in cameras:
            self.camera_combo.addItem(f"{info.title}   {self._translate(BACKEND_TITLES[info.backend])}", info.identifier)
        self._message = " ".join(self._translate(problem) for problem in problems) if problems and not cameras else ""
        if not cameras:
            self._status = NO_CAMERA
            self._check_when_ready = False
            self._show_status()
            return
        earlier = str((self._earlier or {}).get("camera", {}).get("identifier", ""))
        known = [info.identifier for info in cameras]
        wanted = next((name for name in (self._wanted, earlier) if name in known), known[0])
        self.camera_combo.setCurrentIndex(known.index(wanted))
        if self.isVisible() and (self._state is None or self._state.info.identifier != wanted):
            self._connect(wanted)

    def _camera_chosen(self) -> None:
        identifier = self.camera_combo.currentData()
        if identifier and (self._state is None or self._state.info.identifier != identifier):
            self._connect(identifier)

    def _connect(self, identifier: str) -> None:
        info = next((item for item in self._cameras if item.identifier == identifier), None)
        if info is None:
            return
        self._wanted = identifier
        self._status, self._message = CONNECTING, ""
        self._show_status()
        self._ensure_worker().open(info)

    def _toggle_live(self) -> None:
        if self._state is not None:
            self.worker.close_camera()
        elif self.camera_combo.currentData():
            self._connect(self.camera_combo.currentData())
        else:
            self.search()

    def _camera_opened(self, state: CameraState) -> None:
        self._state = state
        self._status = ""
        self._send_view()
        self._camera_changed(state)

    def _camera_closed(self) -> None:
        if self._check_state != "off":
            self.stop_check()
        self._state = None
        self._status = CAMERA_OFF
        self.settings_panel.set_settings(())
        self._show_formats()
        self._show_hint()
        self._show_status()

    def _camera_failed(self, reason: str) -> None:
        self._camera_closed()
        self._check_when_ready = False
        self._status = reason
        self._show_status()

    def _camera_changed(self, state: CameraState) -> None:
        if self._state is None:
            return
        self._state = state
        self.settings_panel.set_settings(state.settings)
        self._show_formats()
        self._show_hint()
        self._show_status()
        self._follow_picture_size()

    def _camera_message(self, message: str) -> None:
        self._message = self._translate(message)
        self._show_status()

    def _show_formats(self) -> None:
        state, text = self._state, self._translate
        shown = (state.formats, state.current_format) if state is not None else None, text("Picture size")
        if shown == self._shown_formats:
            return  # an open list must not close because a value was refreshed
        self._shown_formats = shown
        self.format_combo.clear()
        if state is not None:
            for item in state.formats:
                parts = [item.size_text]
                if item.fps:
                    parts.append(f"{item.fps:g} FPS")
                parts += [part for part in (item.pixel_format, text(item.note) if item.note else "") if part]
                self.format_combo.addItem("  ·  ".join(parts), item.key)
            self.format_combo.setCurrentIndex(self.format_combo.findData(state.current_format))
        self.format_combo.setEnabled(state is not None)
        has_settings = state is not None and bool(state.settings)
        self.settings_empty_label.setVisible(not has_settings)
        self.settings_empty_label.setText(
            text("The settings appear when a camera is connected." if state is None else "This camera offers no adjustable settings.")
        )
        self.settings_scroll.setVisible(has_settings)

    def _send_view(self) -> None:
        if self.worker is not None:
            ratio = self.live_view.devicePixelRatioF()
            self.worker.set_view(int(self.live_view.width() * ratio), int(self.live_view.height() * ratio), self.live_view.point())

    def _show_preview(self, image: QImage, rate: float) -> None:
        # A picture still on its way when the first verdict came must not replace the judged one.
        judged = self._check_state == "running" and self.live_view.judgement() is not None
        if self._state is not None and not judged:
            image.setDevicePixelRatio(1.0)
            self.live_view.set_image(image)
            self._show_picture_info(rate)
        if self.worker is not None:
            self.worker.picture_shown()

    def _show_picture_info(self, rate: float) -> None:
        size = self.format_combo.currentText().split("  ·  ")[0]
        zoom = self._translate("Real size. Click to see the whole picture." if self.live_view.point() else "Click the picture to check the focus in real size.")
        self.info_label.setText(f"{size}   {rate:.1f} FPS   {zoom}")

    def _show_status(self) -> None:
        live = self._state is not None
        self.live_button.setText(self._translate("Stop Live View" if live else "Start Live View"))
        if not live:
            self.live_view.clear("\n".join(part for part in (self._translate(self._status), self._message) if part))
            self.info_label.setText("")
        elif self._message:
            self.info_label.setText(self._message)
        self._update_actions()

    # ----------------------------------------- live picture and trained model

    def set_check_model(self, title: str) -> None:
        """Name the trained model the live picture can be checked with; empty when there is none."""
        self._check_model = title
        self._show_check()

    def check_state(self) -> str:
        return self._check_state

    def picture_size(self) -> tuple[int, int] | None:
        """Return the size the camera delivers now."""
        state = self._state
        current = next((item for item in state.formats if item.key == state.current_format), None) if state else None
        return (current.width, current.height) if current is not None else None

    def start_check(self) -> None:
        """Start the check, connecting the camera first when it is not live yet."""
        if self._check_state != "off" or not self._check_model:
            return
        self._check_note = None
        if self._state is not None:
            self.check_start_requested.emit()
            return
        self._check_when_ready = True
        if self._status not in (SEARCHING, CONNECTING):
            self._toggle_live()

    def _toggle_check(self) -> None:
        if self._check_state == "off":
            self.start_check()
        else:
            self.stop_check()

    def begin_check(self, checker: PictureChecker, area: CheckedArea) -> bool:
        """Hand the pictures of the camera to ``checker``; ``False`` while their size does not fit the model."""
        self._check_area = area
        if self.picture_size() != (area.width, area.height):
            self._check_when_ready = True
            self.show_check_note(CHECK_WRONG_SIZE, size=f"{area.width} x {area.height}")
            return False
        self._check_when_ready = False
        self._check_note = None
        self._check_state, self._check_rate, self._held = "loading", 0.0, None
        self._ensure_worker().set_checker(checker)
        self._show_check()
        return True

    def check_is_ready(self, device: str) -> None:
        """The model is loaded."""
        if self._check_state == "loading":
            self._check_device = "GPU" if device == "cuda" else "CPU"
            self._check_state = "running"
            self._show_check()

    def stop_check(self) -> None:
        """End the check, or forget that one was asked for."""
        self._check_when_ready = False
        if self._check_state == "off":
            return
        self._check_state, self._held = "off", None
        if self.worker is not None:
            self.worker.set_checker(None)
        self._show_check()
        self.check_stop_requested.emit()

    def show_check_note(self, sentence: str, state: str = "warning", **values: str) -> None:
        """Say why the check does not run (an English sentence with a Japanese entry)."""
        self._check_note = (sentence, values, state)
        self._show_check()

    def fail_check(self, reason: str) -> None:
        """The model stopped by itself."""
        self.stop_check()
        self.show_check_note("The live check ended: {reason}", "error", reason=self._translate(reason or "The model stopped unexpectedly."))

    def _follow_picture_size(self) -> None:
        """Another picture size was chosen: pause while it does not fit, go on when it does."""
        area = self._check_area
        fits = area is not None and self.picture_size() == (area.width, area.height)
        if self._check_state != "off" and not fits:
            self.stop_check()
            self._check_when_ready = True
            self.show_check_note(CHECK_WRONG_SIZE, size=f"{area.width} x {area.height}")
        elif self._check_state == "off" and self._check_when_ready and (fits or self._check_note is None):
            self._check_when_ready = False
            self._check_note = None
            self.check_start_requested.emit()

    def _picture_taken_for_check(self, number: int, image: QImage, part: tuple[float, float, float, float], rate: float) -> None:
        if self._check_state == "off":
            return
        self._held = (image, part, rate)
        self.check_picture_ready.emit(number)

    def show_judgement(self, judgement: LiveJudgement, rate: float) -> None:
        """Show the verdict on the picture that was handed over last."""
        if self._check_state != "running" or self._held is None or self._state is None:
            return
        (image, part, camera_rate), self._held = self._held, None
        self.live_view.set_checked_image(image, part, judgement, self._check_area)
        now = monotonic()
        if now - self._check_text_time >= CHECK_TEXT_INTERVAL_SECONDS or self.score_area.isHidden():
            self._check_text_time = now
            self._check_rate = rate
            self.score_bar.set_score(judgement.score, judgement.threshold)
            text = self._translate
            self.score_label.setText(f"{text('Score')} {format_number(judgement.score)}   {text('Threshold')} {format_number(judgement.threshold)}")
            self._show_picture_info(camera_rate)
            self._show_check()

    def _show_check(self) -> None:
        text, state = self._translate, ""
        if self._check_state == "loading":
            message = text(CHECK_LOADING)
        elif self._check_state == "running":
            message = f"{self._check_model}   ·   {self._check_device}"
            if self._check_rate:
                message += f"   ·   {self._check_rate:.1f} {text('pictures checked per second')}"
        elif self._check_note is not None:
            sentence, values, state = self._check_note
            message = text(sentence).format(**values)
        elif self._check_model:
            message = text(CHECK_OFFER).format(model=self._check_model)
        else:
            message = text(CHECK_NO_MODEL)
        self.check_label.setText(message)
        _set_state(self.check_label, state)
        running = self._check_state != "off"
        self.check_button.setText(text("Stop Live Check" if running else "Start Live Check"))
        self.check_button.setEnabled(running or bool(self._check_model))
        self.score_area.setVisible(self._check_state == "running" and self.live_view.judgement() is not None)

    # ------------------------------------------------------------------ hints

    def _show_hint(self) -> None:
        """Warn about what makes OK and NG pictures differ for another reason than the part."""
        state, text = self._state, self._translate
        message, can_restore = "", False
        if state is not None:
            values = {setting.key: setting.value for setting in state.settings}
            titles = {setting.key: text(setting.title) for setting in state.settings} | {"format": text("Picture size")}
            earlier = self._earlier
            taken = self._counts[capture.OK] + self._counts[capture.NG]
            changed = capture.differences(earlier, state.current_format, values) if earlier and taken else []
            automatic = state.active_automatics()
            if changed:
                message = text(CHANGED_HINT).format(names=", ".join(titles.get(key, key) for key in changed))
                can_restore = earlier.get("camera", {}).get("name") == state.info.name
            elif automatic:
                message = text(AUTOMATIC_HINT).format(names=", ".join(text(setting.title) for setting in automatic))
            else:
                message = self._size_advice(state)
        self.hint_label.setText(message)
        _set_state(self.hint_label, "warning" if message else "")
        self.restore_button.setVisible(can_restore)
        self.hint_area.setVisible(bool(message))

    def _size_advice(self, state: CameraState) -> str:
        """Say it before the pictures are taken: afterwards all of them would have to be taken again."""
        current = next((item for item in state.formats if item.key == state.current_format), None)
        if current is None or current.width * current.height <= LARGE_PICTURE_PIXELS:
            return ""
        fitting = [item for item in state.formats if item.width * item.height <= LARGE_PICTURE_PIXELS]
        if not fitting:
            return ""
        # The same view in fewer pixels is better than a part of the view.
        shape = current.width / current.height
        best = min(fitting, key=lambda item: ("full view" not in item.note, abs(item.width / item.height - shape) > 0.02, -item.width * item.height))
        return self._translate(LARGE_HINT).format(size=current.size_text, smaller=best.size_text)

    def _restore_earlier(self) -> None:
        if self.worker is not None and self._earlier is not None:
            self.worker.restore(self._earlier)

    def _settings_restored(self, refused: list[str]) -> None:
        if refused:
            self._camera_message("The camera did not accept every earlier setting. Check the picture.")

    # --------------------------------------------------------------- pictures

    def take_picture(self, kind: str) -> None:
        if self._state is None or self._project_root is None or self.worker is None:
            return
        self.worker.capture((kind, self._folders[kind], self._project_root))

    def _picture_arrived(self, request: tuple[str, Path, Path], picture: np.ndarray) -> None:
        kind, folder, root = request
        if root != self._project_root or self._state is None:
            return
        info = self._state.info
        self._saving.start(_SaveTask(folder, kind, picture, self._session, info.serial or info.name, self._save_signals))

    def _picture_was_saved(self, kind: str, path: Path, small: QImage) -> None:
        if self._folders.get(kind) != path.parent:
            return  # another project was opened in the meantime; the picture is where it belongs
        colors = theme_colors(active_theme())
        self._counts[kind] += 1
        self.live_view.flash(f"{self._translate('Saved as OK' if kind == capture.OK else 'Saved as NG')}   {self._counts[kind]}", colors["series_good" if kind == capture.OK else "series_ng"])
        moment = path.stem.split("_")[2]
        item = QListWidgetItem(self._strip_icon(kind, small), f"{moment[:2]}:{moment[2:4]}:{moment[4:6]}")
        item.setData(Qt.ItemDataRole.UserRole, (kind, path))
        item.setToolTip(str(path))
        self.strip.insertItem(0, item)
        self.strip.setCurrentItem(item)
        while self.strip.count() > STRIP_LENGTH:
            self.strip.takeItem(self.strip.count() - 1)
        self._remember_settings()
        self._show_counts()
        self._update_actions()
        self.picture_saved.emit(kind, path)

    def _strip_icon(self, kind: str, small: QImage) -> QPixmap:
        colors = theme_colors(active_theme())
        icon = QPixmap(STRIP_ICON)
        icon.fill(QColor(colors["placeholder"]))
        painter = QPainter(icon)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        size = small.size().scaled(STRIP_ICON, Qt.AspectRatioMode.KeepAspectRatio)
        painter.drawImage(QRectF((STRIP_ICON.width() - size.width()) / 2, (STRIP_ICON.height() - size.height()) / 2, size.width(), size.height()), small)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(colors["series_good" if kind == capture.OK else "series_ng"]))
        painter.drawRoundedRect(QRectF(3, 3, 28, 17), 4, 4)
        painter.setPen(QColor(colors["selection_text"]))
        font = QFont(self.font())
        font.setPixelSize(11)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(QRectF(3, 3, 28, 17), int(Qt.AlignmentFlag.AlignCenter), capture.PREFIXES[kind])
        painter.end()
        return icon

    def _remember_settings(self) -> None:
        """Keep the settings of the newest picture with the project (written by the camera's thread)."""
        if self.worker is None or self._state is None or self._project_root is None:
            return
        root, info = self._project_root, self._state.info
        camera = {"backend": info.backend, "identifier": info.identifier, "name": info.name, "serial": info.serial}

        def receive(snapshot: dict[str, Any]) -> None:
            try:
                capture.write_settings(root, camera, snapshot)
            except OSError:
                return  # only a convenience; the picture itself is saved
            self._settings_stored.emit(root)

        self.worker.snapshot(receive)

    def _read_stored_settings(self, root: Path) -> None:
        if root == self._project_root:
            self._earlier = capture.read_settings(root)
            self._show_hint()

    def _saving_failed(self, reason: str) -> None:
        self._message = f"{self._translate('The picture could not be saved.')} {reason}"
        self._show_status()

    def wait_for_saving(self, timeout_ms: int = 10000) -> bool:
        return self._saving.waitForDone(timeout_ms)

    def _current(self) -> tuple[str, Path] | None:
        item = self.strip.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else None

    def _delete_current(self) -> None:
        """Move the selected picture to the Windows recycle bin."""
        from PySide6.QtCore import QFile

        current = self._current()
        if current is None:
            return
        kind, path = current
        if path.exists():
            moved = QFile.moveToTrash(str(path))
            if not (moved[0] if isinstance(moved, tuple) else moved):
                self._saving_failed(self._translate("The picture could not be deleted."))
                return
        capture.forget_capture(path)
        self.strip.takeItem(self.strip.currentRow())
        self._counts[kind] = max(self._counts[kind] - 1, 0)
        self._show_counts()
        self._update_actions()
        self.picture_deleted.emit(kind, path)

    def _paint_current(self) -> None:
        current = self._current()
        if current is not None and current[0] == capture.NG:
            self.paint_requested.emit(current[1])

    def _update_actions(self) -> None:
        ready = self._state is not None and self._project_root is not None
        self.ok_button.setEnabled(ready)
        self.ng_button.setEnabled(ready)
        current = self._current()
        self.delete_button.setEnabled(current is not None)
        self.paint_button.setEnabled(current is not None and current[0] == capture.NG)
        self.train_button.setEnabled(self._project_root is not None and self._counts[capture.OK] >= MINIMUM_GOOD_IMAGES)

    def stop(self) -> None:
        """Finish saving and give the camera back; called when the window closes."""
        self.wait_for_saving()
        if self.worker is not None:
            self.worker.shut_down()
