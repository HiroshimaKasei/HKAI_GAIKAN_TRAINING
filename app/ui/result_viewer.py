"""The small image viewer on the Results page.

It shows what the trained model said about each final-test image (original, heat map, overlay,
decision, score) and lets the operator test new images with the same model without leaving the
page.  The viewer only displays: ``MainWindow`` starts the model in its worker process and hands
each result to :meth:`ResultViewer.add_tested_prediction`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

from PySide6.QtCore import QModelIndex, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListView,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QStyle,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)

from app.core.image_explorer import OUTCOME_CORRECT, OUTCOME_TITLES, ExplorerImage, path_key
from app.core.result_charts import format_number
from app.core.result_viewer import (
    OUTCOME_UNKNOWN,
    decision_counts,
    final_test_images,
    is_ng,
    is_testable_path,
    viewer_outcome,
    with_tested_image,
)
from app.models.prediction_result import PredictionResult
from app.ui.charts import active_theme
from app.ui.elided_label import ElidedLabel
from app.ui.pages.explorer_page import (
    VIEW_HEATMAP,
    VIEW_ORIGINAL,
    VIEW_OVERLAY,
    ExplorerModel,
    ImagePreview,
    read_scaled_image,
)
from app.ui.styles import theme_colors

SOURCE_FINAL_TEST = "final_test"
SOURCE_NEW = "new"
SOURCE_TITLES = ((SOURCE_FINAL_TEST, "Final-test images"), (SOURCE_NEW, "New images"))
VIEW_TITLES = ((VIEW_ORIGINAL, "Original"), (VIEW_HEATMAP, "Heat map"), (VIEW_OVERLAY, "Overlay"))

CELL_SIZE = QSize(108, 92)
PICTURE_HEIGHT = 60


class ResultThumbnailDelegate(QStyledItemDelegate):
    """Draw one tested image: thumbnail, the model's decision, a mark when the truth is known, name."""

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
        cell = QRectF(option.rect).adjusted(2, 2, -2, -2)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        painter.setPen(QPen(QColor(colors["accent" if selected else "subtle_border"]), 2.0 if selected else 1.0))
        painter.setBrush(QColor(colors["surface"]))
        painter.drawRoundedRect(cell, 6, 6)

        picture = QRectF(cell.left() + 4, cell.top() + 4, cell.width() - 8, PICTURE_HEIGHT)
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
        font.setPixelSize(10)
        font.setBold(True)
        painter.setFont(font)
        # What the model decided for this image.
        badge = QRectF(picture.left() + 4, picture.top() + 4, 26, 16)
        painter.setBrush(QColor(colors["series_ng" if is_ng(image) else "series_good"]))
        painter.drawRoundedRect(badge, 4, 4)
        painter.setPen(QColor(colors["selection_text"]))
        painter.drawText(badge, int(Qt.AlignmentFlag.AlignCenter), "NG" if is_ng(image) else "OK")
        # Right or wrong, only where the ground truth is known (final-test images).
        outcome = viewer_outcome(image)
        if outcome != OUTCOME_UNKNOWN:
            mark = QRectF(picture.right() - 20, picture.top() + 4, 16, 16)
            wrong = outcome != OUTCOME_CORRECT
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(colors["error" if wrong else "ok"]))
            painter.drawEllipse(mark)
            painter.setPen(QColor(colors["window"]))
            painter.drawText(mark, int(Qt.AlignmentFlag.AlignCenter), "✕" if wrong else "✓")

        font.setBold(False)
        font.setPixelSize(11)
        painter.setFont(font)
        painter.setPen(QColor(colors["text"]))
        name_rect = QRectF(cell.left() + 4, picture.bottom() + 2, cell.width() - 8, 20)
        name = painter.fontMetrics().elidedText(image.path.name, Qt.TextElideMode.ElideMiddle, int(name_rect.width()))
        painter.drawText(name_rect, int(Qt.AlignmentFlag.AlignCenter), name)
        painter.restore()


class ResultViewer(QGroupBox):
    """Look at tested images and test new ones with the displayed model."""

    test_image_requested = Signal()
    test_folder_requested = Signal()
    test_camera_requested = Signal()
    cancel_requested = Signal()
    path_dropped = Signal(object)

    PREVIEW_BOUND = QSize(1600, 1600)

    def __init__(self) -> None:
        super().__init__("Check Images")
        self.setObjectName("ResultViewer")
        self.setAcceptDrops(True)
        self.setMinimumWidth(400)
        self._translate: Callable[[str], str] = lambda text: text
        self._final: list[ExplorerImage] = []
        self._new: list[ExplorerImage] = []
        self._run_key: str | None = None
        self._testable = False
        self._new_run_key: str | None = None
        self._source = SOURCE_FINAL_TEST
        self._wanted_view = VIEW_OVERLAY
        self._view = VIEW_OVERLAY
        self._current: ExplorerImage | None = None
        self._running = False
        self._test_state = "idle"
        self._status: tuple = ("",)
        self._test_keys: set[str] = set()
        self._test_count = 0
        self._select_next_arrival = False
        self._stop_asked = False

        root = QVBoxLayout(self)
        root.setSpacing(8)

        # First row: which images are listed, and the buttons that test new ones.  They are at the
        # top so that they are in view as soon as the Results page opens.
        top = QHBoxLayout()
        top.setSpacing(0)
        self.source_buttons: dict[str, QPushButton] = {}
        sources = QButtonGroup(self)
        sources.setExclusive(True)
        for index, (key, title) in enumerate(SOURCE_TITLES):
            button = QPushButton(title)
            button.setObjectName("HeaderToggle")
            button.setCheckable(True)
            button.setProperty("segment", "first" if index == 0 else "last")
            button.clicked.connect(lambda _checked=False, selected=key: self.show_source(selected))
            sources.addButton(button)
            top.addWidget(button)
            self.source_buttons[key] = button
        self.source_buttons[SOURCE_FINAL_TEST].setChecked(True)
        self.test_image_button = QPushButton("Test an Image...")
        self.test_image_button.setObjectName("PrimaryButton")
        self.test_folder_button = QPushButton("Test a Folder...")
        self.cancel_button = QPushButton("Stop Test")
        self.cancel_button.setVisible(False)
        top.addStretch(1)
        top.addSpacing(10)
        top.addWidget(self.test_image_button)
        top.addSpacing(6)
        top.addWidget(self.test_folder_button)
        top.addWidget(self.cancel_button)
        root.addLayout(top)

        # Second row: what the model is doing, and how many images are listed.
        info = QHBoxLayout()
        info.setSpacing(8)
        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(8)
        self.progress_bar.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.progress_bar.setMinimumWidth(60)
        self.progress_bar.setMaximumWidth(140)
        self.progress_bar.setVisible(False)
        self.status_label = QLabel("")
        self.status_label.setObjectName("ViewerStatus")
        self.status_label.setWordWrap(True)
        self.status_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.status_label.setVisible(False)
        self.count_label = QLabel("")
        self.count_label.setObjectName("CardText")
        self.count_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        info.addWidget(self.progress_bar)
        info.addWidget(self.status_label, stretch=2)
        info.addStretch(1)
        info.addWidget(self.count_label)
        root.addLayout(info)

        self.preview = ImagePreview()
        self.preview.setMinimumSize(240, 170)
        root.addWidget(self.preview, stretch=1)

        views = QHBoxLayout()
        views.setSpacing(0)
        self.view_buttons: dict[str, QPushButton] = {}
        view_group = QButtonGroup(self)
        view_group.setExclusive(True)
        for index, (key, title) in enumerate(VIEW_TITLES):
            button = QPushButton(title)
            button.setObjectName("HeaderToggle")
            button.setCheckable(True)
            button.setProperty("segment", "first" if index == 0 else ("last" if index == len(VIEW_TITLES) - 1 else "middle"))
            button.clicked.connect(lambda _checked=False, selected=key: self.set_view(selected))
            view_group.addButton(button)
            views.addWidget(button)
            self.view_buttons[key] = button
        views.addStretch(1)
        self.test_camera_button = QPushButton("Test with the Camera")
        views.addSpacing(10)
        views.addWidget(self.test_camera_button)
        root.addLayout(views)

        decision = QHBoxLayout()
        decision.setSpacing(10)
        self.decision_badge = QLabel("-")
        self.decision_badge.setObjectName("StatusBadge")
        self.score_label = QLabel("")
        self.outcome_badge = QLabel("")
        self.outcome_badge.setObjectName("StatusBadge")
        self.outcome_badge.setVisible(False)
        self.file_label = ElidedLabel("-")
        self.file_label.setObjectName("CardText")
        self.file_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.file_label.setMinimumWidth(60)
        decision.addWidget(self.decision_badge)
        decision.addWidget(self.score_label)
        decision.addWidget(self.outcome_badge)
        decision.addWidget(self.file_label, stretch=1)
        root.addLayout(decision)

        self.model = ExplorerModel(self)
        self.image_list = QListView()
        self.image_list.setObjectName("ExplorerList")
        self.image_list.setViewMode(QListView.ViewMode.IconMode)
        self.image_list.setFlow(QListView.Flow.LeftToRight)
        self.image_list.setWrapping(False)
        self.image_list.setMovement(QListView.Movement.Static)
        self.image_list.setUniformItemSizes(True)
        self.image_list.setSpacing(2)
        self.image_list.setSelectionMode(QListView.SelectionMode.SingleSelection)
        self.image_list.setHorizontalScrollMode(QListView.ScrollMode.ScrollPerPixel)
        self.image_list.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.image_list.setItemDelegate(ResultThumbnailDelegate(self.image_list))
        self.image_list.setModel(self.model)
        self.image_list.setFixedHeight(CELL_SIZE.height() + 28)
        self.image_list.setAccessibleName("Tested images")
        self.image_list.selectionModel().currentChanged.connect(self._current_changed)
        root.addWidget(self.image_list)

        self.test_image_button.clicked.connect(self.test_image_requested)
        self.test_folder_button.clicked.connect(self.test_folder_requested)
        self.test_camera_button.clicked.connect(self.test_camera_requested)
        self.cancel_button.clicked.connect(self._ask_stop)
        self._refresh()

    # ------------------------------------------------------------ translation

    def set_translator(self, translate: Callable[[str], str]) -> None:
        self._translate = translate
        self.retranslate()

    def retranslate(self) -> None:
        """Render again every text this viewer builds itself (counts, score line, status)."""
        self._show_counts()
        self._show_details(reload_preview=False)
        self._show_status()
        if self._current is None:
            self._show_preview()

    # ------------------------------------------------------------------ lists

    def set_run(
        self, run_key: str | None, predictions: Sequence[PredictionResult] = (), testable: bool = True
    ) -> None:
        """Show the final-test images of the displayed run; ``None`` when no run is displayed.

        ``testable`` says whether the run's folder (and so its model) is there to test new images.
        Images tested afterwards belong to the run that judged them: they are kept while the same
        run stays displayed and dropped when another run takes its place.
        """
        self._run_key = run_key
        self._testable = run_key is not None and testable
        self._final = final_test_images(predictions) if run_key is not None else []
        if run_key is not None and self._new_run_key not in (None, run_key):
            self._new = []
            self._new_run_key = None
        if run_key is None:
            self._status = ("",)
            self._test_state = "idle"
        self._refresh()

    def run_key(self) -> str | None:
        return self._run_key

    def final_test_images(self) -> list[ExplorerImage]:
        return list(self._final)

    def new_images(self) -> list[ExplorerImage]:
        """Return the images tested with the displayed run, newest first."""
        return list(self._new) if self._run_key is not None and self._new_run_key == self._run_key else []

    def shown_images(self) -> list[ExplorerImage]:
        return self.model.images()

    def current_image(self) -> ExplorerImage | None:
        return self._current

    def source(self) -> str:
        return self._source

    def show_source(self, source: str) -> None:
        """Switch between the final-test images and the images tested afterwards."""
        self._source = source if source in self.source_buttons else SOURCE_FINAL_TEST
        self._refresh()

    def select_path(self, path: Path) -> bool:
        key = path_key(path)
        for row, image in enumerate(self.model.images()):
            if path_key(image.path) == key:
                self.image_list.setCurrentIndex(self.model.index(row, 0))
                return True
        return False

    def _images_of(self, source: str) -> list[ExplorerImage]:
        return self._final if source == SOURCE_FINAL_TEST else self.new_images()

    def _refresh(self, keep_selection: bool = True) -> None:
        for key, button in self.source_buttons.items():
            button.setChecked(key == self._source)
        previous = self._current.path if keep_selection and self._current is not None else None
        images = self._images_of(self._source)
        self.model.set_images(images)
        self._current = None
        if images and not (previous is not None and self.select_path(previous)):
            self.image_list.setCurrentIndex(self.model.index(0, 0))
        self._show_counts()
        if self._current is None:
            # Selecting an image above already showed it; an empty list still needs its message.
            self._show_details()
        self._update_actions()

    def _show_counts(self) -> None:
        images = self._images_of(self._source)
        if not images:
            self.count_label.setText("")
            return
        counts = decision_counts(images)
        self.count_label.setText(f"{len(images)} {self._translate('images')}    OK {counts.ok} / NG {counts.ng}")

    # ------------------------------------------------------------------ views

    def set_view(self, view: str) -> None:
        """Choose what the preview shows; the choice is kept for the next image."""
        self._wanted_view = view if view in self.view_buttons else VIEW_ORIGINAL
        self._show_details()

    def view(self) -> str:
        return self._view

    def _view_source(self, image: ExplorerImage, view: str) -> Path | None:
        prediction = image.prediction
        if view == VIEW_ORIGINAL:
            stored = Path(prediction.original_image) if prediction is not None and prediction.original_image else None
            return stored if stored is not None and stored.is_file() else image.path
        if prediction is None:
            return None
        value = prediction.anomaly_map if view == VIEW_HEATMAP else prediction.overlay_image
        return Path(value) if value else None

    def available_views(self, image: ExplorerImage | None = None) -> list[str]:
        image = image or self._current
        if image is None:
            return []
        return [
            key
            for key, _title in VIEW_TITLES
            if (source := self._view_source(image, key)) is not None and source.is_file()
        ]

    def _current_changed(self, current: QModelIndex, _previous: QModelIndex) -> None:
        self._current = self.model.image_at(current.row()) if current.isValid() else None
        self._show_details()

    def _show_details(self, reload_preview: bool = True) -> None:
        text = self._translate
        image = self._current
        available = self.available_views(image)
        self._view = self._wanted_view if self._wanted_view in available else VIEW_ORIGINAL
        for key, button in self.view_buttons.items():
            button.setEnabled(key in available)
            button.setChecked(image is not None and key == self._view)
        prediction = image.prediction if image is not None else None
        self.decision_badge.setVisible(prediction is not None)
        if image is None or prediction is None:
            self._set_badge(self.decision_badge, "-", "")
            self.score_label.setText("")
            self.outcome_badge.setVisible(False)
            self.file_label.setText("")
        else:
            self._set_badge(self.decision_badge, "NG" if is_ng(image) else "OK", "error" if is_ng(image) else "ok")
            self.score_label.setText(
                f"{text('Score')} {format_number(prediction.anomaly_score)}"
                f"    {text('Threshold')} {format_number(prediction.threshold)}"
            )
            outcome = viewer_outcome(image)
            self.outcome_badge.setVisible(outcome != OUTCOME_UNKNOWN)
            if outcome != OUTCOME_UNKNOWN:
                self._set_badge(
                    self.outcome_badge, text(OUTCOME_TITLES[outcome]), "ok" if outcome == OUTCOME_CORRECT else "error"
                )
            self.file_label.setText(image.path.name)
            self.file_label.setToolTip(str(image.path))
        if reload_preview:
            self._show_preview()

    @staticmethod
    def _set_badge(label: QLabel, value: str, state: str) -> None:
        label.setText(value)
        if label.property("state") != state:
            label.setProperty("state", state)
            label.style().unpolish(label)
            label.style().polish(label)

    def _empty_message(self) -> str:
        if self._run_key is None:
            return "Train a model first. The images it was tested on appear here."
        if self._source == SOURCE_FINAL_TEST:
            return "This run has no final-test images."
        if not self._testable:
            return "The folder of this run was not found, so it cannot test new images."
        if self._running:
            return "Testing images" if self._status[0] == "testing" else "Loading the model..."
        return "No image tested yet. Choose an image or a folder below, or drop one here."

    def _show_preview(self) -> None:
        image = self._current
        if image is None:
            self.preview.set_pixmap(QPixmap(), self._translate(self._empty_message()))
            return
        source = self._view_source(image, self._view)
        picture = read_scaled_image(str(source), self.PREVIEW_BOUND) if source is not None and source.is_file() else None
        if picture is None or picture.isNull():
            self.preview.set_pixmap(QPixmap(), self._translate("This image could not be read."))
            return
        self.preview.set_pixmap(QPixmap.fromImage(picture))

    # ---------------------------------------------------------------- testing

    def can_test(self) -> bool:
        """Return whether a test can be started: a run is displayed and no test is running."""
        return self._testable and not self._running

    def is_running(self) -> bool:
        return self._running

    def begin_test(self) -> None:
        """Show the list of new images and wait for the model's first answer."""
        self._test_state = "running"
        self._test_keys = set()
        self._test_count = 0
        self._select_next_arrival = True
        self._stop_asked = False
        self._status = ("loading",)
        self.progress_bar.setRange(0, 0)
        self._source = SOURCE_NEW
        self.set_running(True)
        self._refresh()
        self._show_status()

    def set_test_progress(self, current: int, total: int) -> None:
        if self._test_state != "running" or total <= 0:
            return
        self.progress_bar.setRange(0, total)
        self.progress_bar.setValue(min(current, total))
        self._status = ("testing", min(current, total), total)
        self._show_status()
        if self._current is None:
            self._show_preview()

    def add_tested_prediction(self, prediction: PredictionResult) -> None:
        """Add one answer of the model to the new images (newest first)."""
        if self._run_key is None:
            return
        key = path_key(prediction.source_path)
        if key not in self._test_keys:
            self._test_keys.add(key)
            self._test_count += 1
        self._new = with_tested_image(self.new_images(), prediction, self._test_count - 1)
        self._new_run_key = self._run_key
        if self._source != SOURCE_NEW:
            return
        first = self._select_next_arrival
        self._select_next_arrival = False
        self._refresh(keep_selection=not first)

    def finish_test(self) -> None:
        """The worker reported that every image was tested."""
        if self._test_state != "running":
            return
        self._test_state = "done"
        tested = [image for image in self.new_images() if path_key(image.path) in self._test_keys]
        counts = decision_counts(tested)
        self._status = ("done", counts.ok, counts.ng)
        self._show_status()

    def fail_test(self, message: str) -> None:
        """The test ended without a result; ``message`` says why (shown as it is)."""
        self._test_state = "failed"
        self._status = ("failed", message.strip())
        self._show_status()

    def show_blocked(self, english_reason: str) -> None:
        """Say why a test cannot be started now (an English sentence with a Japanese entry)."""
        self._status = ("blocked", english_reason)
        self._show_status()

    def set_running(self, running: bool) -> None:
        """Follow the worker process; a process that ends without a result was stopped or failed."""
        was_running = self._running
        self._running = running
        if was_running and not running and self._test_state == "running":
            self._test_state = "stopped" if self._stop_asked else "failed"
            self._status = ("stopped",) if self._stop_asked else ("failed", "")
        self._update_actions()
        self._show_status()
        if self._current is None:
            self._show_preview()

    def test_state(self) -> str:
        """Return ``idle``, ``running``, ``done``, ``failed`` or ``stopped``."""
        return self._test_state

    def status_text(self) -> str:
        return self.status_label.text()

    def _ask_stop(self) -> None:
        self._stop_asked = True
        self.cancel_requested.emit()

    def _update_actions(self) -> None:
        ready = self.can_test()
        self.test_image_button.setEnabled(ready)
        self.test_folder_button.setEnabled(ready)
        self.test_camera_button.setEnabled(ready)
        self.test_image_button.setVisible(not self._running)
        self.test_folder_button.setVisible(not self._running)
        self.cancel_button.setVisible(self._running)
        self.progress_bar.setVisible(self._running)

    def _show_status(self) -> None:
        text = self._translate
        kind = self._status[0]
        state = ""
        if kind == "loading":
            message = text("Loading the model...")
        elif kind == "testing":
            message = f"{text('Testing images')}: {self._status[1]} / {self._status[2]}"
        elif kind == "done":
            message = f"{text('Test finished')}: OK {self._status[1]} / NG {self._status[2]}"
        elif kind == "stopped":
            message = text("Test stopped.")
        elif kind == "failed":
            message = f"{text('The test could not be run.')} {self._status[1]}".strip()
            state = "error"
        elif kind == "blocked":
            message = text(self._status[1])
            state = "warning"
        else:
            message = ""
        self.status_label.setText(message)
        self.status_label.setVisible(bool(message))
        if self.status_label.property("state") != state:
            self.status_label.setProperty("state", state)
            self.status_label.style().unpolish(self.status_label)
            self.status_label.style().polish(self.status_label)

    # ------------------------------------------------------------ drag and drop

    @staticmethod
    def _dropped_path(event) -> Path | None:
        urls = event.mimeData().urls() if event.mimeData().hasUrls() else []
        if len(urls) != 1 or not urls[0].isLocalFile():
            return None
        path = Path(urls[0].toLocalFile())
        return path if is_testable_path(path) else None

    def dragEnterEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if self.can_test() and self._dropped_path(event) is not None:
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event) -> None:  # noqa: N802 - Qt naming
        path = self._dropped_path(event)
        if path is None or not self.can_test():
            event.ignore()
            return
        event.acceptProposedAction()
        self.path_dropped.emit(path)

    def stop(self) -> None:
        """Stop decoding thumbnails; called when the window closes."""
        self.model.stop()
