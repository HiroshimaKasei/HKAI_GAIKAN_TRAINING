"""Dataset page: one tab per image folder with an image explorer, plus a check tab.

The page only shows information and collects choices.  Folders are assigned, validated and
split by ``MainWindow`` and the core modules exactly as before; nothing here reads a folder
or changes project data.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QModelIndex, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImageReader, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractItemView,
    QButtonGroup,
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListView,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.core.image_explorer import NG, OK, ExplorerImage
from app.ui.action_layout import ActionLayout
from app.ui.charts import active_theme
from app.ui.elided_label import ElidedLabel
from app.ui.pages.explorer_page import ExplorerModel, ImagePreview, ThumbnailDelegate, read_scaled_image
from app.ui.styles import theme_colors

CHECK_TAB = "check"
MASKS = "masks"

REQUIRED = "Required"
RECOMMENDED = "Recommended"
OPTIONAL = "Optional"


@dataclass(frozen=True, slots=True)
class FolderTab:
    """What one folder tab says about its folder (English source texts)."""

    key: str  # DatasetRole value
    badge: str  # OK, NG or "" (the mask folder)
    tab_title: str
    title: str
    description: str
    requirement: str


FOLDER_TABS = (
    FolderTab(
        "ok_train",
        OK,
        "Good · Training",
        "Good images for training",
        "Good parts the model learns from. This is the only folder you must choose: when the other folders "
        "are empty, the trainer keeps some of these images aside to set the threshold and for the final test.",
        REQUIRED,
    ),
    FolderTab(
        "ok_validation",
        OK,
        "Good · Threshold",
        "Good images for setting the threshold",
        "Good images used only to set the pass/fail threshold, never for training. "
        "Leave this empty to let the trainer take them from the other good images.",
        OPTIONAL,
    ),
    FolderTab(
        "ng_validation",
        NG,
        "Defect · Threshold",
        "Defect images for setting the threshold",
        "Defect images used only to set the pass/fail threshold, never for training. "
        "Leave this empty to let the trainer take them from the final-test defect images.",
        OPTIONAL,
    ),
    FolderTab(
        "ok_test",
        OK,
        "Good · Final test",
        "Good images for the final test",
        "Good images kept apart from training to measure the finished model. "
        "When no good threshold folder is chosen, some of them set the threshold instead.",
        OPTIONAL,
    ),
    FolderTab(
        "ng_test",
        NG,
        "Defect · Final test",
        "Defect images for the final test",
        "Defect images used to measure how many defects the finished model finds, never for training. "
        "Without defect images the result cannot tell how many defects would be missed.",
        RECOMMENDED,
    ),
    FolderTab(
        MASKS,
        "",
        "Defect masks",
        "Defect masks",
        "Black-and-white pictures that mark where the defect is in each defect image. "
        "Only needed to measure how well the defect area is located.",
        OPTIONAL,
    ),
)


class FolderTabButton(QAbstractButton):
    """One tab: a coloured OK/NG mark, a title and a line telling what the folder holds."""

    ICON = 30
    HEIGHT = 58

    def __init__(self, key: str, badge: str) -> None:
        super().__init__()
        self.key = key
        self.badge = badge
        self._title = ""
        self._detail = ""
        self._state = ""
        self._uniform_width = 0
        self.setObjectName("FolderTab")
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def set_texts(self, title: str, detail: str, state: str = "") -> None:
        """Show ``title`` and ``detail``; ``state`` is "", "ok", "warning" or "error"."""
        self._title = title
        self._detail = detail
        self._state = state
        self.setAccessibleName(f"{title}: {detail}")
        self.setToolTip(f"{title}\n{detail}")
        self.updateGeometry()
        self.update()

    def title(self) -> str:
        return self._title

    def detail(self) -> str:
        return self._detail

    def state(self) -> str:
        return self._state

    def set_uniform_width(self, width: int) -> None:
        if width != self._uniform_width:
            self._uniform_width = width
            self.updateGeometry()

    def _fonts(self) -> tuple[QFont, QFont]:
        title_font = QFont(self.font())
        title_font.setPixelSize(13)
        title_font.setBold(True)
        detail_font = QFont(self.font())
        detail_font.setPixelSize(12)
        return title_font, detail_font

    def content_width(self) -> int:
        title_font, detail_font = self._fonts()
        text_width = max(
            QFontMetrics(title_font).horizontalAdvance(self._title),
            QFontMetrics(detail_font).horizontalAdvance(self._detail),
        )
        return 12 + self.ICON + 10 + text_width + 16

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt naming
        return QSize(max(self.content_width(), self._uniform_width, 120), self.HEIGHT)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt naming
        return self.sizeHint()

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt naming
        colors = theme_colors(active_theme())
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        frame = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        checked = self.isChecked()
        if checked:
            background = colors["accent_surface"]
        elif self.underMouse() and self.isEnabled():
            background = colors["button"]
        else:
            background = colors["surface"]
        focused = self.hasFocus()
        painter.setPen(
            QPen(QColor(colors["accent" if checked or focused else "subtle_border"]), 2.0 if focused else 1.2)
        )
        painter.setBrush(QColor(background))
        painter.drawRoundedRect(frame, 9, 9)

        icon = QRectF(12, (self.height() - self.ICON) / 2, self.ICON, self.ICON)
        self._paint_icon(painter, icon, colors)

        title_font, detail_font = self._fonts()
        left = icon.right() + 10
        width = self.width() - left - 10
        painter.setFont(title_font)
        painter.setPen(QColor(colors["strong_text" if checked else "text"]))
        painter.drawText(
            QRectF(left, 9, width, 20),
            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
            QFontMetrics(title_font).elidedText(self._title, Qt.TextElideMode.ElideRight, int(width)),
        )
        painter.setFont(detail_font)
        detail_color = {"warning": "warning_text", "error": "error_text"}.get(self._state, "muted_text")
        painter.setPen(QColor(colors[detail_color]))
        painter.drawText(
            QRectF(left, 30, width, 18),
            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
            QFontMetrics(detail_font).elidedText(self._detail, Qt.TextElideMode.ElideRight, int(width)),
        )
        painter.end()

    def _paint_icon(self, painter: QPainter, icon: QRectF, colors: dict[str, str]) -> None:
        painter.setPen(Qt.PenStyle.NoPen)
        if self.badge in (OK, NG):
            painter.setBrush(QColor(colors["series_ng" if self.badge == NG else "series_good"]))
            painter.drawRoundedRect(icon, 7, 7)
            font = QFont(self.font())
            font.setPixelSize(12)
            font.setBold(True)
            painter.setFont(font)
            painter.setPen(QColor(colors["selection_text"]))
            painter.drawText(icon, int(Qt.AlignmentFlag.AlignCenter), self.badge)
            return
        painter.setBrush(QColor(colors["input"]))
        painter.setPen(QPen(QColor(colors["border"]), 1.0))
        painter.drawRoundedRect(icon, 7, 7)
        if self.key == CHECK_TAB:
            ink = {"error": "error", "warning": "warning"}.get(self._state, "accent")
            pen = QPen(QColor(colors[ink]), 2.4)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            tick = QPainterPath(QPointF(icon.left() + 8, icon.center().y() + 1))
            tick.lineTo(icon.left() + 13, icon.center().y() + 6)
            tick.lineTo(icon.right() - 7, icon.center().y() - 6)
            painter.drawPath(tick)
        else:
            # A defect mask: a light blob on a dark picture.
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(colors["muted_text"]))
            painter.drawEllipse(QRectF(icon.left() + 8, icon.top() + 10, 13, 10))


class StatTile(QFrame):
    """A small framed number with a caption under it."""

    def __init__(self, caption: str, value: str = "-", minimum_width: int = 150) -> None:
        super().__init__()
        self.setObjectName("StatTile")
        self.setMinimumWidth(minimum_width)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 9, 14, 9)
        layout.setSpacing(1)
        self.value_label = QLabel(value)
        self.value_label.setObjectName("StatValue")
        self.caption_label = QLabel(caption)
        self.caption_label.setObjectName("StatCaption")
        layout.addWidget(self.value_label)
        layout.addWidget(self.caption_label)


def _set_state(widget: QWidget, state: str) -> None:
    if widget.property("state") != state:
        widget.setProperty("state", state)
        widget.style().unpolish(widget)
        widget.style().polish(widget)


class DatasetPage(QWidget):
    """Choose the image folders, look at their images and check the dataset."""

    refresh_requested = Signal()
    paint_requested = Signal(object)  # path of an NG image, or None: start with the first one without a mask

    ROLES = tuple((tab.title, tab.key) for tab in FOLDER_TABS)
    PREVIEW_BOUND = QSize(1600, 1600)
    NO_FOLDER = "-"

    def __init__(self) -> None:
        super().__init__()
        self._translate: Callable[[str], str] = lambda text: text
        self._tabs = {tab.key: tab for tab in FOLDER_TABS}
        self._images: dict[str, list[ExplorerImage]] = {}
        self._listed = False
        self._loading = False
        self._project_open = False
        self._current_key = FOLDER_TABS[0].key
        self._current_image: ExplorerImage | None = None
        self._validation: tuple[int, int] | None = None
        self._split: tuple[Mapping[str, Mapping[str, int]] | None, str, str, str] = (None, "", "", "")

        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 28)
        root.setSpacing(14)

        self.intro_label = QLabel(
            "Each tab is one group of images. Choose a folder for it, then look at the images below. "
            "Only the first tab is required."
        )
        self.intro_label.setObjectName("QuickSubtitle")
        self.intro_label.setWordWrap(True)
        root.addWidget(self.intro_label)

        # ------------------------------------------------------------- tabs
        tab_holder = QWidget()
        tab_row = ActionLayout(tab_holder)
        tab_row.setContentsMargins(0, 0, 0, 0)
        tab_row.setSpacing(8)
        self.tab_group = QButtonGroup(self)
        self.tab_group.setExclusive(True)
        self.tab_buttons: dict[str, FolderTabButton] = {}
        for tab in FOLDER_TABS:
            self._add_tab_button(tab_row, tab.key, tab.badge)
        self._add_tab_button(tab_row, CHECK_TAB, "")
        root.addWidget(tab_holder)

        # ---------------------------------------------------------- actions
        actions = ActionLayout()
        self.import_mode_label = QLabel("Import Mode")
        self.import_mode_combo = QComboBox()
        self.import_mode_combo.addItems(["Copy images into project", "Reference original folder"])
        self.import_mode_combo.setToolTip(
            "Copy images into project keeps the project complete even when the original folder is moved."
        )
        self.validate_button = QPushButton("Validate Dataset")
        self.validate_button.setObjectName("PrimaryButton")
        self.clear_button = QPushButton("Clear Dataset Selection")
        self.clear_button.setObjectName("AlertButton")
        actions.addWidget(self._row(self.import_mode_label, self.import_mode_combo))
        actions.addWidget(self.validate_button)
        actions.addWidget(self.clear_button)
        root.addLayout(actions)

        # ------------------------------------------------------------ views
        self.folder_view = self._build_folder_view()
        self.check_view = self._build_check_view()
        self.check_view.setVisible(False)
        root.addWidget(self.folder_view, stretch=1)
        root.addWidget(self.check_view, stretch=1)

        # Toggled, not clicked: the arrow keys move between the tabs without a click.
        self.tab_group.buttonToggled.connect(lambda button, checked: self.show_tab(button.key) if checked else None)
        self.search_edit.textChanged.connect(self._apply_search)
        self.refresh_button.clicked.connect(self.refresh_requested)
        self.image_list.selectionModel().currentChanged.connect(self._current_changed)
        self.show_tab(self._current_key)
        self.retranslate()

    # ------------------------------------------------------------- building

    def _add_tab_button(self, row: ActionLayout, key: str, badge: str) -> None:
        button = FolderTabButton(key, badge)
        self.tab_group.addButton(button)
        self.tab_buttons[key] = button
        row.addWidget(button)

    @staticmethod
    def _row(*widgets: QWidget) -> QWidget:
        """Put widgets side by side, centred on one line, as one unit of a wrapping row."""
        holder = QWidget()
        layout = QHBoxLayout(holder)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        for widget in widgets:
            layout.addWidget(widget)
        return holder

    def _build_folder_view(self) -> QWidget:
        view = QWidget()
        layout = QVBoxLayout(view)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)

        # Only the card of the shown tab is visible; hidden cards take no room.
        self.role_widgets: dict[str, dict[str, QWidget]] = {}
        self.folder_cards: dict[str, QFrame] = {}
        for tab in FOLDER_TABS:
            card = self._build_folder_card(tab)
            card.setVisible(False)
            self.folder_cards[tab.key] = card
            layout.addWidget(card)

        explorer = QFrame()
        explorer.setObjectName("Card")
        explorer_layout = QVBoxLayout(explorer)
        explorer_layout.setContentsMargins(18, 14, 18, 16)
        explorer_layout.setSpacing(10)
        tools = ActionLayout()
        self.images_title = QLabel("Images in this folder")
        self.images_title.setObjectName("CardTitle")
        self.summary_label = QLabel("")
        self.summary_label.setObjectName("CardText")
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Search file name")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setMinimumWidth(180)
        self.refresh_button = QPushButton("Refresh")
        tools.addWidget(self._row(self.images_title, self.summary_label))
        tools.addWidget(self._row(self.search_edit, self.refresh_button))
        explorer_layout.addLayout(tools)

        self.empty_label = QLabel("")
        self.empty_label.setObjectName("CardText")
        self.empty_label.setWordWrap(True)
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setMinimumHeight(120)
        explorer_layout.addWidget(self.empty_label)

        self.splitter = QSplitter()
        self.splitter.setChildrenCollapsible(False)
        self.model = ExplorerModel(self)
        self.image_list = QListView()
        self.image_list.setObjectName("ExplorerList")
        self.image_list.setViewMode(QListView.ViewMode.IconMode)
        self.image_list.setResizeMode(QListView.ResizeMode.Adjust)
        self.image_list.setMovement(QListView.Movement.Static)
        self.image_list.setUniformItemSizes(True)
        self.image_list.setSpacing(4)
        self.image_list.setWrapping(True)
        self.image_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.image_list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.image_list.setItemDelegate(ThumbnailDelegate(self.image_list))
        self.image_list.setModel(self.model)
        self.image_list.setMinimumSize(200, 340)
        self.image_list.setAccessibleName("Images")
        self.splitter.addWidget(self.image_list)

        detail = QWidget()
        detail_layout = QVBoxLayout(detail)
        detail_layout.setContentsMargins(12, 0, 0, 0)
        detail_layout.setSpacing(8)
        self.preview = ImagePreview()
        self.preview.setMinimumSize(200, 200)
        detail_layout.addWidget(self.preview, stretch=1)
        self.detail_form = QFormLayout()
        self.detail_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.file_label = ElidedLabel(self.NO_FOLDER)
        self.size_label = QLabel(self.NO_FOLDER)
        self.mask_label = QLabel(self.NO_FOLDER)
        self.detail_form.addRow("File", self.file_label)
        self.detail_form.addRow("Image size", self.size_label)
        self.detail_form.addRow("Mask", self.mask_label)
        detail_layout.addLayout(self.detail_form)
        self.paint_button = QPushButton("Paint Defect Area")
        self.paint_button.clicked.connect(self._request_painting)
        detail_layout.addWidget(self.paint_button, alignment=Qt.AlignmentFlag.AlignLeft)
        detail.setMinimumWidth(220)
        self.splitter.addWidget(detail)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 2)
        explorer_layout.addWidget(self.splitter, stretch=1)
        layout.addWidget(explorer, stretch=1)
        return view

    def _build_folder_card(self, tab: FolderTab) -> QFrame:
        card = QFrame()
        card.setObjectName("Card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 14, 18, 16)
        layout.setSpacing(10)

        heading = ActionLayout()
        title_label = QLabel(tab.title)
        title_label.setObjectName("CardTitle")
        tag_label = QLabel(tab.requirement)
        tag_label.setObjectName("TagLabel")
        tag_label.setProperty("state", "required" if tab.requirement == REQUIRED else "")
        heading.addWidget(title_label)
        heading.addWidget(tag_label)
        layout.addLayout(heading)

        description = QLabel(tab.description)
        description.setObjectName("CardText")
        description.setWordWrap(True)
        layout.addWidget(description)

        path_row = QHBoxLayout()
        path_row.setSpacing(8)
        path_label = ElidedLabel(self.NO_FOLDER)
        path_label.setObjectName("QuickPath")
        path_label.setAccessibleName("Folder Path")
        import_button = QPushButton("Select Folder")
        browse_button = QPushButton("Open Folder")
        path_row.addWidget(path_label, stretch=1)
        path_row.addWidget(import_button)
        path_row.addWidget(browse_button)
        if tab.key == "masks":
            self.paint_masks_button = QPushButton("Paint Masks")
            self.paint_masks_button.clicked.connect(lambda: self.paint_requested.emit(None))
            path_row.addWidget(self.paint_masks_button)
        layout.addLayout(path_row)

        tiles = ActionLayout()
        count_tile = StatTile("Image Count", "0")
        invalid_tile = StatTile("Invalid Images", "0")
        resolution_tile = StatTile("Source Resolution")
        color_tile = StatTile("Color Mode")
        for tile in (count_tile, invalid_tile, resolution_tile, color_tile):
            tiles.addWidget(tile)
        layout.addLayout(tiles)

        if tab.key == MASKS:
            mask_format_label = QLabel(
                "Use a grayscale binary PNG when possible: 0 = background, 255 = defect. "
                "Keep the same dimensions as its NG image and name it image.png or image_mask.png."
            )
            mask_format_label.setObjectName("MaskFormat")
            mask_format_label.setWordWrap(True)
            layout.addWidget(mask_format_label)
        self.role_widgets[tab.key] = {
            "path": path_label,
            "count": count_tile.value_label,
            "invalid": invalid_tile.value_label,
            "resolution": resolution_tile.value_label,
            "color": color_tile.value_label,
            "import_button": import_button,
            "browse_button": browse_button,
            "title": title_label,
            "description": description,
        }
        return card

    def _build_check_view(self) -> QWidget:
        view = QFrame()
        view.setObjectName("Card")
        layout = QVBoxLayout(view)
        layout.setContentsMargins(18, 14, 18, 16)
        layout.setSpacing(12)
        self.check_title = QLabel("Dataset Validation")
        self.check_title.setObjectName("CardTitle")
        layout.addWidget(self.check_title)
        self.check_help = QLabel(
            "Validate Dataset reads every folder and lists what has to be fixed before training. "
            "Choosing a folder also runs this check."
        )
        self.check_help.setObjectName("CardText")
        self.check_help.setWordWrap(True)
        layout.addWidget(self.check_help)
        self.check_banner = QLabel("")
        self.check_banner.setObjectName("CheckBanner")
        self.check_banner.setWordWrap(True)
        layout.addWidget(self.check_banner)

        self.split_title = QLabel("Effective Split")
        self.split_title.setObjectName("CardTitle")
        layout.addWidget(self.split_title)
        split_row = ActionLayout()
        self.split_tiles = {
            "training": StatTile("Training", minimum_width=190),
            "validation": StatTile("Threshold calibration", minimum_width=190),
            "final_test": StatTile("Final test", minimum_width=190),
        }
        for tile in self.split_tiles.values():
            split_row.addWidget(tile)
        layout.addLayout(split_row)
        self.split_note = QLabel("")
        self.split_note.setObjectName("CardText")
        self.split_note.setWordWrap(True)
        layout.addWidget(self.split_note)
        self.provenance_help_label = QLabel(
            "Optional capture_metadata.csv in each image folder keeps related captures together. "
            "Without metadata, capture independence is unverified."
        )
        self.provenance_help_label.setWordWrap(True)
        self.provenance_help_label.setObjectName("ModelSupport")
        layout.addWidget(self.provenance_help_label)

        self.issues_title = QLabel("Problems found")
        self.issues_title.setObjectName("CardTitle")
        layout.addWidget(self.issues_title)
        self.validation_table = QTableWidget(0, 4)
        self.validation_table.setHorizontalHeaderLabels(["Level", "Role", "Message", "Path"])
        self.validation_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.validation_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.validation_table.setAlternatingRowColors(True)
        self.validation_table.setWordWrap(False)
        self.validation_table.verticalHeader().setVisible(False)
        header = self.validation_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        header.setMinimumSectionSize(70)
        self.validation_table.setColumnWidth(0, 90)
        self.validation_table.setColumnWidth(1, 110)
        self.validation_table.setColumnWidth(3, 260)
        self.validation_table.setMinimumHeight(200)
        layout.addWidget(self.validation_table, stretch=1)
        return view

    # ----------------------------------------------------------------- tabs

    def show_tab(self, key: str) -> None:
        """Show the folder tab ``key`` (a dataset role) or the check tab."""
        if key not in self.tab_buttons:
            return
        if not self.tab_buttons[key].isChecked():
            self.tab_buttons[key].setChecked(True)  # comes back here through the toggled signal
            return
        self.folder_view.setVisible(key != CHECK_TAB)
        self.check_view.setVisible(key == CHECK_TAB)
        if key == CHECK_TAB:
            return
        changed = key != self._current_key
        self._current_key = key
        for card_key, card in self.folder_cards.items():
            card.setVisible(card_key == key)
        if changed and self.search_edit.text():
            self.search_edit.clear()  # also relists
        else:
            self._apply_search()

    def show_check_tab(self) -> None:
        self.show_tab(CHECK_TAB)

    def current_tab(self) -> str:
        """Return the key of the tab on screen."""
        return CHECK_TAB if self.tab_buttons[CHECK_TAB].isChecked() else self._current_key

    # ----------------------------------------------------------------- data

    def set_translator(self, translate: Callable[[str], str]) -> None:
        self._translate = translate
        self.retranslate()

    def retranslate(self) -> None:
        """Re-render the texts this page composes itself in the active language."""
        self._update_tabs()
        self._update_explorer_texts()
        self._show_details(reload_preview=False)
        self._render_validation()
        self._render_split()
        self.image_list.viewport().update()

    def set_project_open(self, is_open: bool) -> None:
        """Say whether a project is open; closing forgets the listed images."""
        changed = is_open != self._project_open
        self._project_open = is_open
        if not is_open:
            self._images = {}
            self._listed = False
            self._loading = False
        if changed or not is_open:
            self._apply_search()
        else:
            self._update_explorer_texts()  # keep the selected image
        self._update_tabs()

    def set_images_loading(self) -> None:
        """Tell the operator that the folders are being read."""
        self._loading = True
        self._update_explorer_texts()

    def set_folder_images(self, images: Mapping[str, Sequence[ExplorerImage]]) -> None:
        """Show the listed images of every folder (``{dataset role: images}``)."""
        selected = self._current_image.path if self._current_image is not None else None
        self._images = {key: list(items) for key, items in images.items()}
        self._listed = True
        self._loading = False
        self._apply_search()
        if selected is not None:
            self.select_path(selected)
        self._update_tabs()

    def folder_images(self, key: str) -> list[ExplorerImage]:
        return list(self._images.get(key, ()))

    def shown_images(self) -> list[ExplorerImage]:
        return self.model.images()

    def current_image(self) -> ExplorerImage | None:
        return self._current_image

    def select_path(self, path: Path) -> bool:
        """Select the thumbnail of ``path``; returns whether it is listed in the shown tab."""
        for row, image in enumerate(self.model.images()):
            if image.path == path:
                self.image_list.setCurrentIndex(self.model.index(row, 0))
                return True
        return False

    def update_folder_summaries(self) -> None:
        """Refresh the tab lines after the folder labels in ``role_widgets`` changed."""
        self._update_tabs()
        self._update_explorer_texts()

    def stop(self) -> None:
        """Stop thumbnail decoding; called when the window closes."""
        self.model.stop()

    # ----------------------------------------------------------- validation

    def set_validation_rows(self, rows: list[tuple[str, str, str, str]]) -> None:
        """Populate validation rows."""
        self.validation_table.setRowCount(len(rows))
        for row_index, values in enumerate(rows):
            for column_index, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setToolTip(value)
                self.validation_table.setItem(row_index, column_index, item)

    def set_validation_summary(self, errors: int, warnings: int) -> None:
        """Show how many problems the last check found."""
        self._validation = (errors, warnings)
        self._render_validation()

    def clear_validation(self) -> None:
        """Forget the last check (another project, or the folders were cleared)."""
        self._validation = None
        self._split = (None, "", "", "")
        self.set_validation_rows([])
        self._render_validation()
        self._render_split()

    def validation_summary_text(self) -> str:
        return self.check_banner.text()

    def set_effective_split(
        self,
        counts: Mapping[str, Mapping[str, int]] | None,
        seed: object = "",
        method: object = "",
        error: str = "",
    ) -> None:
        """Show how many images each use gets, or why the split cannot be made."""
        self._split = (counts, str(seed), str(method), error)
        self._render_split()

    def effective_split_text(self) -> str:
        """Return the shown split as plain text (tests and screen readers)."""
        parts = [
            f"{tile.caption_label.text()}: {tile.value_label.text()}" for tile in self.split_tiles.values()
        ]
        return "\n".join([*parts, self.split_note.text()])

    def _render_validation(self) -> None:
        text = self._translate
        button = self.tab_buttons[CHECK_TAB]
        if self._validation is None:
            message, short, state = "Not checked yet. Click Validate Dataset.", "Not checked yet", ""
        else:
            errors, warnings = self._validation
            if errors:
                message = f"{errors} {text('error(s)')}, {warnings} {text('warning(s)')}. " + text(
                    "Fix the errors before training."
                )
                short, state = f"{errors} {text('error(s)')}", "error"
            elif warnings:
                message = f"0 {text('error(s)')}, {warnings} {text('warning(s)')}. " + text(
                    "Training is possible; read the warnings first."
                )
                short, state = f"{warnings} {text('warning(s)')}", "warning"
            else:
                message, short, state = "No problems found. The dataset is ready for training.", "No problems", "ok"
        self.check_banner.setText(text(message))
        _set_state(self.check_banner, "" if state == "ok" else state)
        button.set_texts(text("Check"), text(short), state)
        self._sync_tab_widths()

    def _render_split(self) -> None:
        text = self._translate
        counts, seed, method, error = self._split
        for key, tile in self.split_tiles.items():
            values = counts.get(key) if counts else None
            if values is None:
                tile.value_label.setText(self.NO_FOLDER)
            elif key == "training":
                tile.value_label.setText(f"OK {values.get('ok', 0)}")
            else:
                tile.value_label.setText(f"OK {values.get('ok', 0)}  ·  NG {values.get('ng', 0)}")
        if counts:
            self.split_note.setText(f"{text('Split Seed')}: {seed}    {text('Evaluation Method')}: {method}")
        elif error:
            self.split_note.setText(f"{text('Split unavailable')}: {error}")
        else:
            self.split_note.setText(text("The split is shown after the dataset is checked."))

    # ------------------------------------------------------------- explorer

    def _folder_path(self, key: str) -> str:
        label = self.role_widgets[key]["path"]
        path = label.text() if isinstance(label, QLabel) else ""
        return "" if path == self.NO_FOLDER else path

    def _stored_count(self, key: str) -> int:
        label = self.role_widgets[key]["count"]
        value = label.text() if isinstance(label, QLabel) else ""
        return int(value) if value.isdigit() else 0

    def _update_tabs(self) -> None:
        text = self._translate
        for tab in FOLDER_TABS:
            button = self.tab_buttons[tab.key]
            state = ""
            if not self._folder_path(tab.key):
                if tab.requirement == REQUIRED:
                    detail, state = text("Required: choose a folder"), "warning"
                else:
                    detail = f"{text(tab.requirement)} · {text('Not selected')}"
            else:
                count = len(self._images[tab.key]) if tab.key in self._images else self._stored_count(tab.key)
                detail = f"{count} {text('images')}"
            button.set_texts(text(tab.tab_title), detail, state)
            # The folder still to choose is the highlighted action of its tab.
            import_button = self.role_widgets[tab.key]["import_button"]
            wanted = "" if self._folder_path(tab.key) else "PrimaryButton"
            if import_button.objectName() != wanted:
                import_button.setObjectName(wanted)
                import_button.style().unpolish(import_button)
                import_button.style().polish(import_button)
        self._sync_tab_widths()

    def _sync_tab_widths(self) -> None:
        width = max(button.content_width() for button in self.tab_buttons.values())
        for button in self.tab_buttons.values():
            button.set_uniform_width(width)

    def _apply_search(self) -> None:
        needle = self.search_edit.text().strip().casefold()
        images = self._images.get(self._current_key, [])
        shown = [image for image in images if needle in image.path.name.casefold()] if needle else images
        self.model.set_images(shown)
        self._current_image = None
        if shown:
            self.image_list.setCurrentIndex(self.model.index(0, 0))
        self._update_explorer_texts()
        self._show_details()

    def _update_explorer_texts(self) -> None:
        text = self._translate
        total = len(self._images.get(self._current_key, ()))
        shown = self.model.rowCount()
        if not self._project_open:
            reason = "Open or create a project to see its images."
        elif not self._folder_path(self._current_key):
            reason = "No folder is selected for this tab yet. Click Select Folder to choose the images."
        elif self._loading or not self._listed:
            reason = "Reading the image folders..."
        elif not total:
            reason = "No images were found in this folder."
        elif not shown:
            reason = "No images match the search."
        else:
            reason = ""
        self.summary_label.setText(f"{text('Showing')} {shown} / {total}" if total else "")
        self.empty_label.setText(text(reason))
        self.empty_label.setVisible(bool(reason))
        self.splitter.setVisible(not reason)
        has_mask_row = self._tabs[self._current_key].badge == NG
        self.detail_form.setRowVisible(self.mask_label, has_mask_row)
        self.paint_button.setVisible(has_mask_row)
        self.paint_masks_button.setEnabled(self._project_open)

    def _request_painting(self) -> None:
        if self._current_image is not None:
            self.paint_requested.emit(self._current_image.path)

    def _current_changed(self, current: QModelIndex, _previous: QModelIndex) -> None:
        self._current_image = self.model.image_at(current.row()) if current.isValid() else None
        self._show_details()

    def _show_details(self, reload_preview: bool = True) -> None:
        text = self._translate
        image = self._current_image
        self.paint_button.setEnabled(image is not None)
        if image is None:
            self.file_label.setText(self.NO_FOLDER)
            self.size_label.setText(self.NO_FOLDER)
            self.mask_label.setText(self.NO_FOLDER)
            self.preview.set_pixmap(QPixmap(), text("Select an image to see it here."))
            return
        self.file_label.setText(image.path.name)
        self.file_label.setToolTip(str(image.path))
        self.mask_label.setText(text("Mask found") if image.mask_path is not None else text("No mask"))
        if not reload_preview:
            if self.preview.pixmap().isNull():
                self.preview.set_pixmap(QPixmap(), text("This image could not be read."))
            return
        size = QImageReader(str(image.path)).size()
        self.size_label.setText(f"{size.width()} x {size.height()}" if size.isValid() else self.NO_FOLDER)
        picture = read_scaled_image(str(image.path), self.PREVIEW_BOUND)
        if picture.isNull():
            self.preview.set_pixmap(QPixmap(), text("This image could not be read."))
            return
        self.preview.set_pixmap(QPixmap.fromImage(picture))
