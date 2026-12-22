"""Image Explorer page: browse the project's good and defect images with their ground truth.

Thumbnails are decoded on worker threads and the list is a model/view, so a folder with thousands
of images stays responsive.  The page only reads files; it never changes project data.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
from pathlib import Path

from PySide6.QtCore import (
    QAbstractListModel,
    QModelIndex,
    QObject,
    QRect,
    QRectF,
    QRunnable,
    QSize,
    Qt,
    QThreadPool,
    QUrl,
    Signal,
)
from PySide6.QtGui import QColor, QDesktopServices, QFont, QImage, QImageReader, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QStyle,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)

from app.core.image_explorer import (
    FOLDER_TITLES,
    NG,
    OK,
    OUTCOME_CORRECT,
    OUTCOME_FALSE_ALARM,
    OUTCOME_MISSED,
    OUTCOME_NOT_TESTED,
    OUTCOME_TITLES,
    SPLIT_CALIBRATION,
    SPLIT_FINAL_TEST,
    SPLIT_TITLES,
    SPLIT_TRAINING,
    SPLIT_UNASSIGNED,
    ExplorerImage,
    count_images,
    filter_images,
)
from app.core.result_charts import format_number
from app.ui.action_layout import ActionLayout
from app.ui.charts import active_theme
from app.ui.elided_label import ElidedLabel
from app.ui.styles import theme_colors

THUMBNAIL_SIZE = QSize(160, 116)
CELL_SIZE = QSize(176, 160)
ANY_SPLIT = "*"

VIEW_ORIGINAL = "original"
VIEW_HEATMAP = "heatmap"
VIEW_OVERLAY = "overlay"
VIEW_MASK = "mask"
VIEW_TITLES = (
    (VIEW_ORIGINAL, "Original"),
    (VIEW_HEATMAP, "Heat map"),
    (VIEW_OVERLAY, "Overlay"),
    (VIEW_MASK, "Defect mask"),
)


def read_scaled_image(path: str, bound: QSize) -> QImage:
    """Decode ``path`` no larger than ``bound`` (aspect ratio kept); a null image when unreadable."""
    reader = QImageReader(path)
    reader.setAutoTransform(True)
    size = reader.size()
    if size.isValid() and (size.width() > bound.width() or size.height() > bound.height()):
        reader.setScaledSize(size.scaled(bound, Qt.AspectRatioMode.KeepAspectRatio))
    return reader.read()


class _ThumbnailSignals(QObject):
    loaded = Signal(str, QImage)


class _ThumbnailTask(QRunnable):
    def __init__(self, path: str, signals: _ThumbnailSignals) -> None:
        super().__init__()
        self._path = path
        self._signals = signals

    def run(self) -> None:  # noqa: D102 - Qt override
        image = read_scaled_image(self._path, THUMBNAIL_SIZE)
        try:
            self._signals.loaded.emit(self._path, image)
        except RuntimeError:
            pass  # the page was closed while this thumbnail was being decoded


class ExplorerModel(QAbstractListModel):
    """The filtered images, with thumbnails decoded lazily off the UI thread."""

    IMAGE_ROLE = int(Qt.ItemDataRole.UserRole) + 1
    CACHE_LIMIT = 3000

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._images: list[ExplorerImage] = []
        self._rows: dict[str, int] = {}
        self._thumbnails: OrderedDict[str, QPixmap] = OrderedDict()
        self._pending: set[str] = set()
        self._signals = _ThumbnailSignals(self)
        self._signals.loaded.connect(self._store_thumbnail)
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(max(2, min(4, QThreadPool.globalInstance().maxThreadCount())))

    def set_images(self, images: Sequence[ExplorerImage]) -> None:
        self.beginResetModel()
        self._images = list(images)
        self._rows = {str(image.path): row for row, image in enumerate(self._images)}
        self.endResetModel()

    def images(self) -> list[ExplorerImage]:
        return list(self._images)

    def image_at(self, row: int) -> ExplorerImage | None:
        return self._images[row] if 0 <= row < len(self._images) else None

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802, B008 - Qt naming
        return 0 if parent.isValid() else len(self._images)

    def data(self, index: QModelIndex, role: int = int(Qt.ItemDataRole.DisplayRole)):
        image = self.image_at(index.row()) if index.isValid() else None
        if image is None:
            return None
        if role == int(Qt.ItemDataRole.DisplayRole):
            return image.path.name
        if role == int(Qt.ItemDataRole.ToolTipRole):
            return str(image.path)
        if role == self.IMAGE_ROLE:
            return image
        return None

    def thumbnail(self, path: Path) -> QPixmap | None:
        """Return the cached thumbnail, starting its decode when it is not ready yet."""
        key = str(path)
        cached = self._thumbnails.get(key)
        if cached is not None:
            self._thumbnails.move_to_end(key)
            return cached
        if key not in self._pending:
            self._pending.add(key)
            self._pool.start(_ThumbnailTask(key, self._signals))
        return None

    def wait_for_thumbnails(self, timeout_ms: int = 5000) -> bool:
        """Block until queued thumbnails are decoded (used by tests and screenshots)."""
        return self._pool.waitForDone(timeout_ms)

    def stop(self) -> None:
        """Drop queued decodes and wait for the running ones; called when the window closes."""
        self._pool.clear()
        self._pool.waitForDone(3000)

    def _store_thumbnail(self, key: str, image: QImage) -> None:
        self._pending.discard(key)
        self._thumbnails[key] = QPixmap.fromImage(image) if not image.isNull() else QPixmap()
        while len(self._thumbnails) > self.CACHE_LIMIT:
            self._thumbnails.popitem(last=False)
        row = self._rows.get(key)
        if row is not None:
            index = self.index(row, 0)
            self.dataChanged.emit(index, index, [int(Qt.ItemDataRole.DecorationRole)])


class ThumbnailDelegate(QStyledItemDelegate):
    """Draw one image cell: thumbnail, ground-truth badge, result mark and file name."""

    def sizeHint(self, _option, _index) -> QSize:  # noqa: N802 - Qt naming
        return CELL_SIZE

    def paint(self, painter: QPainter, option, index: QModelIndex) -> None:
        model = index.model()
        image = index.data(ExplorerModel.IMAGE_ROLE)
        if not isinstance(image, ExplorerImage) or not isinstance(model, ExplorerModel):
            return
        colors = theme_colors(active_theme())
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        cell = QRectF(option.rect).adjusted(3, 3, -3, -3)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        painter.setPen(QPen(QColor(colors["accent" if selected else "subtle_border"]), 2.0 if selected else 1.0))
        painter.setBrush(QColor(colors["surface"]))
        painter.drawRoundedRect(cell, 6, 6)

        picture = QRectF(cell.left() + 5, cell.top() + 5, cell.width() - 10, THUMBNAIL_SIZE.height())
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(colors["placeholder"]))
        painter.drawRoundedRect(picture, 4, 4)
        thumbnail = model.thumbnail(image.path)
        if thumbnail is not None and not thumbnail.isNull():
            scaled = thumbnail.size().scaled(picture.size().toSize(), Qt.AspectRatioMode.KeepAspectRatio)
            target = QRectF(
                picture.left() + (picture.width() - scaled.width()) / 2,
                picture.top() + (picture.height() - scaled.height()) / 2,
                scaled.width(),
                scaled.height(),
            )
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            painter.drawPixmap(target, thumbnail, QRectF(thumbnail.rect()))

        font = QFont(option.font)
        font.setPixelSize(11)
        font.setBold(True)
        painter.setFont(font)
        # Ground truth: the folder the operator put the image in.
        # A picture without ground truth (a defect mask) gets no badge.
        if image.ground_truth:
            badge = QRectF(picture.left() + 5, picture.top() + 5, 30, 18)
            painter.setBrush(QColor(colors["series_ng" if image.is_defect else "series_good"]))
            painter.drawRoundedRect(badge, 4, 4)
            painter.setPen(QColor(colors["selection_text"]))
            painter.drawText(badge, int(Qt.AlignmentFlag.AlignCenter), image.ground_truth)
        # Result of the displayed run, when this image was part of its final test.
        outcome = image.outcome
        if outcome != OUTCOME_NOT_TESTED:
            mark = QRectF(picture.right() - 25, picture.top() + 5, 20, 20)
            wrong = outcome != OUTCOME_CORRECT
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(colors["error" if wrong else "ok"]))
            painter.drawEllipse(mark)
            painter.setPen(QColor(colors["window"]))
            painter.drawText(mark, int(Qt.AlignmentFlag.AlignCenter), "✕" if wrong else "✓")

        font.setBold(False)
        font.setPixelSize(12)
        painter.setFont(font)
        painter.setPen(QColor(colors["text"]))
        name_rect = QRectF(cell.left() + 6, picture.bottom() + 4, cell.width() - 12, 22)
        name = painter.fontMetrics().elidedText(image.path.name, Qt.TextElideMode.ElideMiddle, int(name_rect.width()))
        painter.drawText(name_rect, int(Qt.AlignmentFlag.AlignCenter), name)
        painter.restore()


class ImagePreview(QWidget):
    """Show one image as large as the panel allows, keeping its aspect ratio."""

    def __init__(self) -> None:
        super().__init__()
        self._pixmap = QPixmap()
        self._message = ""
        self.setMinimumSize(260, 220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_pixmap(self, pixmap: QPixmap, message: str = "") -> None:
        self._pixmap = pixmap
        self._message = message
        self.update()

    def pixmap(self) -> QPixmap:
        return self._pixmap

    def message(self) -> str:
        return self._message

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt naming
        colors = theme_colors(active_theme())
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(colors["placeholder"]))
        painter.drawRoundedRect(QRectF(self.rect()), 6, 6)
        if self._pixmap.isNull():
            painter.setPen(QColor(colors["muted_text"]))
            painter.drawText(
                self.rect().adjusted(12, 12, -12, -12),
                int(Qt.AlignmentFlag.AlignCenter) | int(Qt.TextFlag.TextWordWrap),
                self._message,
            )
        else:
            area = self.rect().adjusted(6, 6, -6, -6)
            scaled = self._pixmap.size().scaled(area.size(), Qt.AspectRatioMode.KeepAspectRatio)
            target = QRect(
                area.left() + (area.width() - scaled.width()) // 2,
                area.top() + (area.height() - scaled.height()) // 2,
                scaled.width(),
                scaled.height(),
            )
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            painter.drawPixmap(target, self._pixmap)
        painter.end()


def mask_overlay(image: QImage, mask: QImage, color: str) -> QImage:
    """Return ``image`` with the white area of ``mask`` tinted in ``color``."""
    base = image.convertToFormat(QImage.Format.Format_ARGB32_Premultiplied)
    alpha = mask.convertToFormat(QImage.Format.Format_Grayscale8).scaled(
        base.size(), Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.FastTransformation
    )
    tint = QImage(base.size(), QImage.Format.Format_ARGB32)
    tint.fill(QColor(color))
    tint.setAlphaChannel(alpha)
    painter = QPainter(base)
    painter.setOpacity(0.55)
    painter.drawImage(0, 0, tint)
    painter.end()
    return base


class ExplorerPage(QWidget):
    """Browse project images by ground truth, by how a run used them, and by result."""

    refresh_requested = Signal()
    paint_requested = Signal(object)  # path of a defect image
    ui_text_changed = Signal()

    PREVIEW_BOUND = QSize(1600, 1600)

    def __init__(self) -> None:
        super().__init__()
        self._translate: Callable[[str], str] = lambda text: text
        self._all_images: list[ExplorerImage] = []
        self._empty_reason = "Open or create a project to see its images."
        self._run_title = ""
        self._current: ExplorerImage | None = None
        self._view = VIEW_ORIGINAL

        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 28)
        root.setSpacing(12)

        self.intro_label = QLabel(
            "Every image of the project. OK and NG are the ground truth: the folder you put the image in. "
            "After training, final-test images also show what the model decided."
        )
        self.intro_label.setObjectName("ModelSupport")
        self.intro_label.setWordWrap(True)
        root.addWidget(self.intro_label)

        filters = ActionLayout()
        self.ground_truth_combo = QComboBox()
        for label, value in (("All images", ""), ("Good (OK)", OK), ("Defect (NG)", NG)):
            self.ground_truth_combo.addItem(label, value)
        self.split_combo = QComboBox()
        for label, value in (
            ("Any use", ANY_SPLIT),
            ("Training", SPLIT_TRAINING),
            ("Threshold calibration", SPLIT_CALIBRATION),
            ("Final test", SPLIT_FINAL_TEST),
            ("Not used by a run yet", SPLIT_UNASSIGNED),
        ):
            self.split_combo.addItem(label, value)
        self.outcome_combo = QComboBox()
        for label, value in (
            ("Any result", ""),
            ("Correct", OUTCOME_CORRECT),
            ("False alarm", OUTCOME_FALSE_ALARM),
            ("Missed defect", OUTCOME_MISSED),
            ("Not tested", OUTCOME_NOT_TESTED),
        ):
            self.outcome_combo.addItem(label, value)
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Search file name")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setMinimumWidth(200)
        self.refresh_button = QPushButton("Refresh")
        self.ground_truth_caption = QLabel("Ground truth")
        self.split_caption = QLabel("Used for")
        self.outcome_caption = QLabel("Result")
        filters.addWidget(self.ground_truth_caption)
        filters.addWidget(self.ground_truth_combo)
        filters.addWidget(self.split_caption)
        filters.addWidget(self.split_combo)
        filters.addWidget(self.outcome_caption)
        filters.addWidget(self.outcome_combo)
        filters.addWidget(self.search_edit)
        filters.addStretch(1)
        filters.addWidget(self.refresh_button)
        root.addLayout(filters)

        self.summary_label = QLabel("")
        self.summary_label.setObjectName("ExplorerSummary")
        self.summary_label.setWordWrap(True)
        root.addWidget(self.summary_label)

        splitter = QSplitter()
        splitter.setChildrenCollapsible(False)
        self.model = ExplorerModel(self)
        self.image_list = QListView()
        self.image_list.setObjectName("ExplorerList")
        self.image_list.setViewMode(QListView.ViewMode.IconMode)
        self.image_list.setResizeMode(QListView.ResizeMode.Adjust)
        self.image_list.setMovement(QListView.Movement.Static)
        self.image_list.setUniformItemSizes(True)
        self.image_list.setSpacing(4)
        self.image_list.setWrapping(True)
        self.image_list.setSelectionMode(QListView.SelectionMode.SingleSelection)
        self.image_list.setVerticalScrollMode(QListView.ScrollMode.ScrollPerPixel)
        self.image_list.setItemDelegate(ThumbnailDelegate(self.image_list))
        self.image_list.setModel(self.model)
        self.image_list.setMinimumSize(380, 420)
        self.image_list.setAccessibleName("Images")
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        self.empty_label = QLabel("")
        self.empty_label.setObjectName("ModelSupport")
        self.empty_label.setWordWrap(True)
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        left_layout.addWidget(self.empty_label)
        left_layout.addWidget(self.image_list, stretch=1)
        splitter.addWidget(left)

        detail = QGroupBox("Selected Image")
        detail_layout = QVBoxLayout(detail)
        view_row = QHBoxLayout()
        view_row.setSpacing(0)
        self.view_buttons: dict[str, QPushButton] = {}
        group = QButtonGroup(detail)
        group.setExclusive(True)
        for index, (key, title) in enumerate(VIEW_TITLES):
            button = QPushButton(title)
            button.setObjectName("HeaderToggle")
            button.setCheckable(True)
            button.setProperty("segment", "first" if index == 0 else ("last" if index == len(VIEW_TITLES) - 1 else "middle"))
            button.clicked.connect(lambda _checked=False, selected=key: self.set_view(selected))
            group.addButton(button)
            view_row.addWidget(button)
            self.view_buttons[key] = button
        view_row.addStretch(1)
        detail_layout.addLayout(view_row)
        self.preview = ImagePreview()
        detail_layout.addWidget(self.preview, stretch=1)
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.file_label = ElidedLabel("-")
        self.folder_label = ElidedLabel("-")
        self.ground_truth_label = QLabel("-")
        self.ground_truth_label.setObjectName("StatusBadge")
        self.usage_label = QLabel("-")
        self.decision_label = QLabel("-")
        self.decision_label.setWordWrap(True)
        self.outcome_label = QLabel("-")
        self.outcome_label.setObjectName("StatusBadge")
        self.size_label = QLabel("-")
        form.addRow("File", self.file_label)
        form.addRow("Folder", self.folder_label)
        form.addRow("Ground truth", self._left_aligned(self.ground_truth_label))
        form.addRow("Used for", self.usage_label)
        form.addRow("Model decision", self.decision_label)
        form.addRow("Result", self._left_aligned(self.outcome_label))
        form.addRow("Image size", self.size_label)
        detail_layout.addLayout(form)
        self.open_folder_button = QPushButton("Open Image Folder")
        self.open_folder_button.setEnabled(False)
        button_row = QHBoxLayout()
        button_row.addWidget(self.open_folder_button)
        self.paint_button = QPushButton("Paint Defect Area")
        self.paint_button.setEnabled(False)
        button_row.addWidget(self.paint_button)
        button_row.addStretch(1)
        detail_layout.addLayout(button_row)
        detail.setMinimumWidth(380)
        splitter.addWidget(detail)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        root.addWidget(splitter, stretch=1)

        self.ground_truth_combo.currentIndexChanged.connect(self._apply_filters)
        self.split_combo.currentIndexChanged.connect(self._apply_filters)
        self.outcome_combo.currentIndexChanged.connect(self._apply_filters)
        self.search_edit.textChanged.connect(self._apply_filters)
        self.refresh_button.clicked.connect(self.refresh_requested)
        self.open_folder_button.clicked.connect(self._open_folder)
        self.paint_button.clicked.connect(lambda: self._current is not None and self.paint_requested.emit(self._current.path))
        self.image_list.selectionModel().currentChanged.connect(self._current_changed)
        self.set_view(VIEW_ORIGINAL)
        self._apply_filters()

    @staticmethod
    def _left_aligned(widget: QWidget) -> QWidget:
        holder = QWidget()
        layout = QHBoxLayout(holder)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(widget)
        layout.addStretch(1)
        return holder

    # ------------------------------------------------------------------- data

    def set_translator(self, translate: Callable[[str], str]) -> None:
        self._translate = translate
        self.retranslate()

    def retranslate(self) -> None:
        """Re-render the texts this page composes itself in the active language."""
        self._update_summary()
        self._show_details(reload_preview=False)
        self.image_list.viewport().update()

    def set_images(self, images: Sequence[ExplorerImage], run_title: str = "", empty_reason: str = "") -> None:
        """Show ``images``; ``run_title`` names the run whose results are attached, if any."""
        selected = self._current.path if self._current is not None else None
        self._all_images = list(images)
        self._run_title = run_title
        self._empty_reason = empty_reason or "This project has no image folders yet. Choose the good images on the Home page."
        self._apply_filters()
        if selected is not None:
            self.select_path(selected)

    def all_images(self) -> list[ExplorerImage]:
        return list(self._all_images)

    def shown_images(self) -> list[ExplorerImage]:
        return self.model.images()

    def set_filters(self, ground_truth: str = "", split: str = ANY_SPLIT, outcome: str = "") -> None:
        """Select filters by value (used by "Explore Images" on the Results page)."""
        for combo, value in (
            (self.ground_truth_combo, ground_truth),
            (self.split_combo, split),
            (self.outcome_combo, outcome),
        ):
            index = combo.findData(value)
            if index >= 0:
                combo.setCurrentIndex(index)

    def select_path(self, path: Path) -> bool:
        """Select the thumbnail of ``path``; returns whether it is currently listed."""
        for row, image in enumerate(self.model.images()):
            if image.path == path:
                self.image_list.setCurrentIndex(self.model.index(row, 0))
                return True
        return False

    def current_image(self) -> ExplorerImage | None:
        return self._current

    def stop(self) -> None:
        self.model.stop()

    def _apply_filters(self) -> None:
        split_value = self.split_combo.currentData()
        shown = filter_images(
            self._all_images,
            ground_truth=str(self.ground_truth_combo.currentData() or ""),
            split=None if split_value == ANY_SPLIT else str(split_value or ""),
            outcome=str(self.outcome_combo.currentData() or ""),
            text=self.search_edit.text(),
        )
        self.model.set_images(shown)
        self._current = None
        if shown:
            self.image_list.setCurrentIndex(self.model.index(0, 0))
        self._update_summary()
        self._show_details()

    def _update_summary(self) -> None:
        text = self._translate
        counts = count_images(self._all_images)
        shown = self.model.rowCount()
        parts = [
            f"{text('Showing')} {shown} / {len(self._all_images)}",
            f"{text('Good')}: {counts.good}",
            f"{text('Defect')}: {counts.defect}",
        ]
        if counts.with_mask:
            parts.append(f"{text('With mask')}: {counts.with_mask}")
        if counts.tested:
            parts.append(f"{text('Tested')}: {counts.tested}")
            parts.append(f"{text('False alarms')}: {counts.false_alarms}")
            parts.append(f"{text('Missed defects')}: {counts.missed}")
        if self._run_title:
            parts.append(f"{text('Results from')}: {self._run_title}")
        self.summary_label.setText("    |    ".join(parts) if self._all_images else "")
        if not self._all_images:
            reason = self._empty_reason
        elif not shown:
            reason = "No images match the filters."
        else:
            reason = ""
        self.empty_label.setText(text(reason))
        self.empty_label.setVisible(bool(reason))
        self.image_list.setVisible(not reason or bool(self._all_images))

    # ---------------------------------------------------------------- details

    def _current_changed(self, current: QModelIndex, _previous: QModelIndex) -> None:
        self._current = self.model.image_at(current.row()) if current.isValid() else None
        self._show_details()

    def set_view(self, view: str) -> None:
        """Choose what the large preview shows for the selected image."""
        self._view = view if view in self.view_buttons else VIEW_ORIGINAL
        for key, button in self.view_buttons.items():
            button.setChecked(key == self._view)
        self._show_preview()

    def view(self) -> str:
        return self._view

    def _view_source(self, image: ExplorerImage, view: str) -> Path | None:
        prediction = image.prediction
        if view == VIEW_ORIGINAL:
            return image.path
        if view == VIEW_MASK:
            return image.mask_path
        if prediction is None:
            return None
        value = prediction.anomaly_map if view == VIEW_HEATMAP else prediction.overlay_image
        return Path(value) if value else None

    def available_views(self, image: ExplorerImage | None = None) -> list[str]:
        """Return the views that have a file for ``image`` (the selected image by default)."""
        image = image or self._current
        if image is None:
            return []
        return [
            key
            for key, _title in VIEW_TITLES
            if (source := self._view_source(image, key)) is not None and source.is_file()
        ]

    def _show_details(self, reload_preview: bool = True) -> None:
        text = self._translate
        image = self._current
        available = self.available_views(image)
        for key, button in self.view_buttons.items():
            button.setEnabled(key in available)
        if image is None:
            for label in (self.file_label, self.folder_label, self.usage_label, self.decision_label, self.size_label):
                label.setText("-")
            self._set_badge(self.ground_truth_label, "-", "")
            self._set_badge(self.outcome_label, "-", "")
            self.open_folder_button.setEnabled(False)
            self.paint_button.setEnabled(False)
            self._show_preview()
            return
        if self._view not in available:
            self._view = VIEW_ORIGINAL
            for key, button in self.view_buttons.items():
                button.setChecked(key == self._view)
        self.file_label.setText(image.path.name)
        self.folder_label.setText(str(image.path.parent))
        self._set_badge(
            self.ground_truth_label,
            text("Defect (NG)") if image.is_defect else text("Good (OK)"),
            "error" if image.is_defect else "ok",
        )
        usage = text(SPLIT_TITLES[image.split])
        folder = FOLDER_TITLES.get(image.folder_role)
        self.usage_label.setText(f"{usage}  ({text(folder)})" if folder else usage)
        prediction = image.prediction
        if prediction is None:
            self.decision_label.setText(text("Not part of the final test of the displayed run"))
        else:
            self.decision_label.setText(
                f"{prediction.predicted_label}    {text('Score')} {format_number(prediction.anomaly_score)}"
                f"    {text('Threshold')} {format_number(prediction.threshold)}"
            )
        outcome = image.outcome
        state = {OUTCOME_CORRECT: "ok", OUTCOME_FALSE_ALARM: "error", OUTCOME_MISSED: "error"}.get(outcome, "")
        self._set_badge(self.outcome_label, text(OUTCOME_TITLES[outcome]), state)
        self.open_folder_button.setEnabled(image.path.parent.is_dir())
        self.paint_button.setEnabled(image.is_defect)
        if reload_preview:
            self._show_preview()

    @staticmethod
    def _set_badge(label: QLabel, value: str, state: str) -> None:
        label.setText(value)
        if label.property("state") != state:
            label.setProperty("state", state)
            label.style().unpolish(label)
            label.style().polish(label)

    def _show_preview(self) -> None:
        image = self._current
        if image is None:
            self.preview.set_pixmap(QPixmap(), self._translate("Select an image to see it here."))
            self.size_label.setText("-")
            return
        source = self._view_source(image, self._view)
        if source is None or not source.is_file():
            self.preview.set_pixmap(QPixmap(), self._translate("This view is not available for the selected image."))
            return
        size = QImageReader(str(image.path)).size()
        self.size_label.setText(f"{size.width()} x {size.height()}" if size.isValid() else "-")
        if self._view == VIEW_MASK:
            original = read_scaled_image(str(image.path), self.PREVIEW_BOUND)
            mask = read_scaled_image(str(source), self.PREVIEW_BOUND)
            picture = (
                mask_overlay(original, mask, theme_colors(active_theme())["series_ng"])
                if not original.isNull() and not mask.isNull()
                else mask
            )
        else:
            picture = read_scaled_image(str(source), self.PREVIEW_BOUND)
        if picture.isNull():
            self.preview.set_pixmap(QPixmap(), self._translate("This image could not be read."))
            return
        self.preview.set_pixmap(QPixmap.fromImage(picture))

    def _open_folder(self) -> None:
        if self._current is not None and self._current.path.parent.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._current.path.parent)))
