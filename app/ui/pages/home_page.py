"""Home page: the three-step Quick Train workflow and project management."""

from __future__ import annotations

from pathlib import Path

from collections.abc import Callable, Sequence

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from app.core.hardware import HardwareInfo, describe_hardware
from app.core.project_library import ProjectSummary, format_timestamp, path_key
from app.core.training_presets import (
    DEFAULT_PRESET_KEY,
    MINIMUM_GOOD_IMAGES,
    PRESETS,
    RECOMMENDED_GOOD_IMAGES,
)
from app.ui.action_layout import ActionLayout
from app.ui.elided_label import ElidedLabel

CUSTOM_PRESET_KEY = "custom"
DEFAULT_DEVICE_KEY = "auto"
DEVICE_OPTIONS = (
    ("auto", "Automatic (recommended)"),
    ("cuda", "GPU"),
    ("cpu", "CPU"),
)

_STATUS_STATES = {
    "Completed": "ok",
    "Failed": "error",
    "Cancelled": "warning",
    "Retraining required": "warning",
}


def _set_state(widget: QWidget, state: str, property_name: str = "state") -> None:
    """Switch a style-sheet state property and re-polish the widget so the new colours apply."""
    if widget.property(property_name) == state:
        return
    widget.setProperty(property_name, state)
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def _image_counts_text(good_images: int, defect_images: int) -> str:
    return f"OK {good_images}  |  NG {defect_images}"


class ProjectRow(QFrame):
    """One project in the project list: name, key facts, status and a single action."""

    open_requested = Signal(str)
    forget_requested = Signal(str)

    def __init__(self, summary: ProjectSummary, is_current: bool, model_title: str) -> None:
        super().__init__()
        self.summary = summary
        self.setObjectName("ProjectRow")
        self.setProperty("current", "true" if is_current else "false")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(12)

        text_column = QVBoxLayout()
        text_column.setSpacing(2)
        self.name_label = ElidedLabel(summary.name, Qt.TextElideMode.ElideRight)
        self.name_label.setObjectName("ProjectRowName")
        if summary.available:
            detail = "  |  ".join(
                (
                    model_title,
                    _image_counts_text(summary.good_images, summary.defect_images),
                    f"Opened: {format_timestamp(summary.last_opened_at)}",
                )
            )
        else:
            detail = "The project folder was not found."
        self.detail_label = ElidedLabel(detail, Qt.TextElideMode.ElideRight)
        self.detail_label.setObjectName("QuickHint")
        self.path_label = ElidedLabel(summary.path, Qt.TextElideMode.ElideMiddle)
        self.path_label.setObjectName("ProjectRowPath")
        text_column.addWidget(self.name_label)
        text_column.addWidget(self.detail_label)
        text_column.addWidget(self.path_label)
        layout.addLayout(text_column, stretch=1)

        self.status_badge = QLabel(summary.status if summary.available else "Missing")
        self.status_badge.setObjectName("StatusBadge")
        self.status_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        _set_state(
            self.status_badge,
            _STATUS_STATES.get(summary.status, "neutral") if summary.available else "error",
        )
        layout.addWidget(self.status_badge, alignment=Qt.AlignmentFlag.AlignVCenter)

        if is_current:
            self.action_button = None
            self.current_badge = QLabel("Open now")
            self.current_badge.setObjectName("StatusBadge")
            self.current_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.current_badge.setMinimumWidth(84)
            _set_state(self.current_badge, "current")
            layout.addWidget(self.current_badge, alignment=Qt.AlignmentFlag.AlignVCenter)
        else:
            self.current_badge = None
            self.action_button = QPushButton("Open" if summary.available else "Remove")
            self.action_button.setMinimumWidth(84)
            if summary.available:
                self.action_button.setToolTip("Open this project")
                self.action_button.clicked.connect(lambda: self.open_requested.emit(summary.path))
            else:
                self.action_button.setToolTip("Remove this entry from the list. No files are deleted.")
                self.action_button.clicked.connect(lambda: self.forget_requested.emit(summary.path))
            layout.addWidget(self.action_button, alignment=Qt.AlignmentFlag.AlignVCenter)


class HomePage(QWidget):
    """Landing page that trains a model from one or two image folders."""

    ui_text_changed = Signal()
    quick_inputs_changed = Signal()
    project_open_requested = Signal(str)
    project_forget_requested = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self._good_folder: Path | None = None
        self._defect_folder: Path | None = None
        self._good_count = 0
        self._defect_count = 0
        self._training_running = False
        self._hardware: HardwareInfo | None = None
        self._hardware_known = False
        # Turns a stored model key such as ``super_add`` into the name shown to the operator.
        self.model_title: Callable[[str], str] = lambda model_name: model_name

        layout = QHBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 28)
        layout.setSpacing(24)
        layout.addWidget(self._build_quick_train_column(), stretch=3)
        layout.addWidget(self._build_project_column(), stretch=2)
        self._refresh_quick_state()

    # ------------------------------------------------------------------ layout

    def _build_quick_train_column(self) -> QWidget:
        column = QWidget()
        column_layout = QVBoxLayout(column)
        column_layout.setContentsMargins(0, 0, 0, 0)
        column_layout.setSpacing(12)

        title = QLabel("Train a model in 3 steps")
        title.setObjectName("QuickTitle")
        subtitle = QLabel("Only good (OK) images are required. Everything else is set automatically.")
        subtitle.setObjectName("QuickSubtitle")
        subtitle.setWordWrap(True)
        column_layout.addWidget(title)
        column_layout.addWidget(subtitle)

        good_card, good_body = self._step_card(
            "1",
            "Good images",
            "Choose a folder of normal, defect-free images. 50 or more images are recommended.",
        )
        self.good_path_edit = self._path_edit()
        self.select_good_button = QPushButton("Select Folder")
        self.select_good_button.setObjectName("PrimaryButton")
        self.good_count_label = QLabel("")
        self.good_count_label.setObjectName("QuickCount")
        good_row = QHBoxLayout()
        good_row.addWidget(self.good_path_edit, stretch=1)
        good_row.addWidget(self.select_good_button)
        good_body.addLayout(good_row)
        good_body.addWidget(self.good_count_label)
        column_layout.addWidget(good_card)

        defect_card, defect_body = self._step_card(
            "2",
            "Defect images (optional)",
            "Real defect images let the app measure detection and choose a better decision threshold.",
        )
        self.defect_path_edit = self._path_edit()
        self.select_defect_button = QPushButton("Select Folder")
        self.clear_defect_button = QPushButton("Clear")
        self.defect_count_label = QLabel("")
        self.defect_count_label.setObjectName("QuickCount")
        defect_row = QHBoxLayout()
        defect_row.addWidget(self.defect_path_edit, stretch=1)
        defect_row.addWidget(self.select_defect_button)
        defect_row.addWidget(self.clear_defect_button)
        defect_body.addLayout(defect_row)
        defect_body.addWidget(self.defect_count_label)
        column_layout.addWidget(defect_card)

        model_card, model_body = self._step_card(
            "3",
            "Model",
            "Pick how the model balances speed and accuracy. You can retrain with another choice at any time.",
        )
        self.preset_group = QButtonGroup(self)
        self.preset_buttons: dict[str, QRadioButton] = {}
        for preset in PRESETS:
            self._add_preset_option(model_body, preset.key, preset.title, preset.description)
        self._custom_preset_widgets = self._add_preset_option(
            model_body,
            CUSTOM_PRESET_KEY,
            "Custom settings",
            "Uses the model chosen on the Training Configuration page in Advanced mode.",
        )
        self.preset_buttons[DEFAULT_PRESET_KEY].setChecked(True)
        self._set_custom_preset_visible(False)
        column_layout.addWidget(model_card)

        column_layout.addWidget(self._build_device_card())

        self.quick_status_label = QLabel("")
        self.quick_status_label.setObjectName("QuickStatus")
        self.quick_status_label.setWordWrap(True)
        column_layout.addWidget(self.quick_status_label)

        start_row = ActionLayout()
        self.quick_start_button = QPushButton("Start Training")
        self.quick_start_button.setObjectName("StartButton")
        self.advanced_settings_button = QPushButton("Open Advanced Settings")
        self.advanced_settings_button.setToolTip(
            "Inspection region, image preprocessing, thresholds and every other detailed setting."
        )
        start_row.addWidget(self.quick_start_button)
        start_row.addWidget(self.advanced_settings_button)
        column_layout.addLayout(start_row)

        column_layout.addStretch(1)

        self.preset_group.idClicked.connect(lambda _id: self.quick_inputs_changed.emit())
        return column

    def _build_device_card(self) -> QFrame:
        """Automatic / GPU / CPU choice, with what was found on this PC."""
        card = QFrame()
        card.setObjectName("QuickStepCard")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(14, 10, 14, 10)
        card_layout.setSpacing(6)
        choice_row = QHBoxLayout()
        choice_row.setSpacing(18)
        title = QLabel("Run on")
        title.setObjectName("QuickStepTitle")
        choice_row.addWidget(title)
        self.device_group = QButtonGroup(self)
        self.device_buttons: dict[str, QRadioButton] = {}
        for key, label in DEVICE_OPTIONS:
            button = QRadioButton(label)
            button.setObjectName("PresetOption")
            self.device_group.addButton(button)
            self.device_buttons[key] = button
            choice_row.addWidget(button)
        choice_row.addStretch(1)
        self.device_buttons[DEFAULT_DEVICE_KEY].setChecked(True)
        self.device_buttons["auto"].setToolTip("Uses the GPU when one is usable, otherwise the CPU.")
        self.device_buttons["cuda"].setToolTip("Always use the NVIDIA GPU. Training stops with an error if it cannot be used.")
        self.device_buttons["cpu"].setToolTip("Always use the CPU. Works on every PC, but is much slower.")
        card_layout.addLayout(choice_row)
        self.hardware_status_label = QLabel("")
        self.hardware_status_label.setObjectName("HardwareStatus")
        self.hardware_status_label.setWordWrap(True)
        self.hardware_details_label = ElidedLabel("", Qt.TextElideMode.ElideRight)
        self.hardware_details_label.setObjectName("QuickHint")
        card_layout.addWidget(self.hardware_status_label)
        card_layout.addWidget(self.hardware_details_label)
        self.device_group.idClicked.connect(lambda _id: self._refresh_hardware_text())
        self.device_group.idClicked.connect(lambda _id: self.quick_inputs_changed.emit())
        self._refresh_hardware_text(notify=False)
        return card

    def _build_project_column(self) -> QWidget:
        column = QWidget()
        column_layout = QVBoxLayout(column)
        column_layout.setContentsMargins(0, 0, 0, 0)
        column_layout.setSpacing(16)

        summary_group = QGroupBox("Current Project")
        summary_layout = QVBoxLayout(summary_group)
        summary_layout.setSpacing(10)
        heading = QHBoxLayout()
        heading.setSpacing(12)
        self.project_name_label = ElidedLabel("-", Qt.TextElideMode.ElideRight)
        self.project_name_label.setObjectName("ProjectName")
        self.status_label = QLabel("Not trained")
        self.status_label.setObjectName("StatusBadge")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        heading.addWidget(self.project_name_label, stretch=1)
        heading.addWidget(self.status_label)
        summary_layout.addLayout(heading)

        self.no_project_label = QLabel(
            "No project is open. Choose your good images on the left to start a new one, "
            "or open a project from the list below."
        )
        self.no_project_label.setObjectName("QuickHint")
        self.no_project_label.setWordWrap(True)
        summary_layout.addWidget(self.no_project_label)

        self.project_facts = QWidget()
        facts_form = QFormLayout(self.project_facts)
        facts_form.setContentsMargins(0, 0, 0, 0)
        facts_form.setHorizontalSpacing(18)
        facts_form.setVerticalSpacing(5)
        self.project_model_label = QLabel("-")
        self.project_images_label = QLabel("-")
        self.last_opened_label = QLabel("-")
        self.created_date_label = QLabel("-")
        self.project_path_label = ElidedLabel("-", Qt.TextElideMode.ElideMiddle)
        self.project_path_label.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        facts_form.addRow("Model", self.project_model_label)
        facts_form.addRow("Images", self.project_images_label)
        facts_form.addRow("Last Opened", self.last_opened_label)
        facts_form.addRow("Created", self.created_date_label)
        facts_form.addRow("Project Path", self.project_path_label)
        summary_layout.addWidget(self.project_facts)

        project_actions = ActionLayout()
        self.save_project_button = QPushButton("Save Project")
        self.save_project_button.setEnabled(False)
        self.open_project_folder_button = QPushButton("Open Folder")
        self.open_project_folder_button.setEnabled(False)
        self.open_project_folder_button.setToolTip("Show the project folder in File Explorer.")
        project_actions.addWidget(self.save_project_button)
        project_actions.addWidget(self.open_project_folder_button)
        summary_layout.addLayout(project_actions)
        column_layout.addWidget(summary_group)

        # Beside the steps rather than below them, so the verdict is visible without scrolling.
        self.last_result_group = QGroupBox("Latest Result")
        result_layout = QVBoxLayout(self.last_result_group)
        self.last_result_label = QLabel("")
        self.last_result_label.setObjectName("ResultSummary")
        self.last_result_label.setWordWrap(True)
        result_actions = ActionLayout()
        self.view_results_button = QPushButton("View Results")
        self.test_images_button = QPushButton("Test New Images")
        result_actions.addWidget(self.view_results_button)
        result_actions.addWidget(self.test_images_button)
        result_layout.addWidget(self.last_result_label)
        result_layout.addLayout(result_actions)
        self.last_result_group.setVisible(False)
        column_layout.addWidget(self.last_result_group)

        projects_group = QGroupBox("Projects")
        projects_layout = QVBoxLayout(projects_group)
        projects_layout.setSpacing(10)
        action_row = ActionLayout()
        self.new_project_button = QPushButton("New Project")
        self.new_project_button.setObjectName("PrimaryButton")
        self.open_project_button = QPushButton("Open From Folder...")
        self.open_project_button.setToolTip("Open a project that is stored outside the projects folder.")
        action_row.addWidget(self.new_project_button)
        action_row.addWidget(self.open_project_button)
        projects_layout.addLayout(action_row)
        self.project_search_edit = QLineEdit()
        self.project_search_edit.setPlaceholderText("Search projects")
        self.project_search_edit.setClearButtonEnabled(True)
        projects_layout.addWidget(self.project_search_edit)
        self.recent_projects_list = QListWidget()
        self.recent_projects_list.setObjectName("RecentProjectsList")
        self.recent_projects_list.setMinimumHeight(150)
        self.recent_projects_list.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.recent_projects_list.setSpacing(3)
        self.recent_projects_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        projects_layout.addWidget(self.recent_projects_list, stretch=1)
        self.projects_empty_label = QLabel(
            "No projects yet. Train a model on the left and it will appear here."
        )
        self.projects_empty_label.setObjectName("QuickHint")
        self.projects_empty_label.setWordWrap(True)
        projects_layout.addWidget(self.projects_empty_label)
        column_layout.addWidget(projects_group, stretch=1)

        self.project_search_edit.textChanged.connect(self._apply_project_filter)
        self.set_current_project(None)
        self.set_projects((), None)
        return column

    @staticmethod
    def _step_card(number: str, title: str, hint: str) -> tuple[QFrame, QVBoxLayout]:
        card = QFrame()
        card.setObjectName("QuickStepCard")
        card_layout = QHBoxLayout(card)
        card_layout.setContentsMargins(14, 12, 14, 12)
        card_layout.setSpacing(12)
        badge = QLabel(number)
        badge.setObjectName("StepBadge")
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge.setFixedSize(30, 30)
        card_layout.addWidget(badge, alignment=Qt.AlignmentFlag.AlignTop)
        body = QVBoxLayout()
        body.setSpacing(6)
        title_label = QLabel(title)
        title_label.setObjectName("QuickStepTitle")
        hint_label = QLabel(hint)
        hint_label.setObjectName("QuickHint")
        hint_label.setWordWrap(True)
        body.addWidget(title_label)
        body.addWidget(hint_label)
        card_layout.addLayout(body, stretch=1)
        return card, body

    @staticmethod
    def _path_edit() -> QLineEdit:
        edit = QLineEdit()
        edit.setReadOnly(True)
        edit.setPlaceholderText("No folder selected")
        return edit

    def _add_preset_option(self, body: QVBoxLayout, key: str, title: str, description: str) -> tuple[QWidget, QWidget]:
        button = QRadioButton(title)
        button.setObjectName("PresetOption")
        description_label = QLabel(description)
        description_label.setObjectName("QuickHint")
        description_label.setWordWrap(True)
        description_label.setIndent(24)
        self.preset_group.addButton(button)
        self.preset_buttons[key] = button
        body.addWidget(button)
        body.addWidget(description_label)
        return button, description_label

    def _set_custom_preset_visible(self, visible: bool) -> None:
        for widget in self._custom_preset_widgets:
            widget.setVisible(visible)

    # ------------------------------------------------------------------- state

    def good_folder(self) -> Path | None:
        """Return the selected folder of good images."""
        return self._good_folder

    def defect_folder(self) -> Path | None:
        """Return the selected folder of defect images."""
        return self._defect_folder

    def good_image_count(self) -> int:
        """Return how many supported images the good folder holds."""
        return self._good_count

    def defect_image_count(self) -> int:
        """Return how many supported images the defect folder holds."""
        return self._defect_count

    def set_good_folder(self, folder: Path | None, image_count: int = 0) -> None:
        """Show the folder of good images and how many images it holds."""
        self._good_folder = folder
        self._good_count = image_count if folder is not None else 0
        self._show_folder(self.good_path_edit, self.good_count_label, folder, self._good_count)
        self._refresh_quick_state()

    def set_defect_folder(self, folder: Path | None, image_count: int = 0) -> None:
        """Show the optional folder of defect images and how many images it holds."""
        self._defect_folder = folder
        self._defect_count = image_count if folder is not None else 0
        self._show_folder(self.defect_path_edit, self.defect_count_label, folder, self._defect_count)
        self._refresh_quick_state()

    @staticmethod
    def _show_folder(edit: QLineEdit, count_label: QLabel, folder: Path | None, image_count: int) -> None:
        text = str(folder) if folder is not None else ""
        edit.setText(text)
        edit.setCursorPosition(0)
        edit.setToolTip(text)
        count_label.setText(f"Images found: {image_count}" if folder is not None else "")

    # ---------------------------------------------------------------- projects

    def set_current_project(self, summary: ProjectSummary | None) -> None:
        """Show the open project's key facts, or a hint when no project is open."""
        has_project = summary is not None
        self.no_project_label.setVisible(not has_project)
        self.project_facts.setVisible(has_project)
        self.status_label.setVisible(has_project)
        self.save_project_button.setEnabled(has_project)
        self.open_project_folder_button.setEnabled(has_project)
        if summary is None:
            self.project_name_label.setText("-")
            self.status_label.setText("Not trained")
            _set_state(self.status_label, "neutral")
            for label in (
                self.project_model_label,
                self.project_images_label,
                self.last_opened_label,
                self.created_date_label,
                self.project_path_label,
            ):
                label.setText("-")
            return
        self.project_name_label.setText(summary.name)
        self.status_label.setText(summary.status)
        _set_state(self.status_label, _STATUS_STATES.get(summary.status, "neutral"))
        self.project_model_label.setText(self.model_title(summary.model_name))
        self.project_images_label.setText(_image_counts_text(summary.good_images, summary.defect_images))
        self.last_opened_label.setText(format_timestamp(summary.last_opened_at))
        self.created_date_label.setText(format_timestamp(summary.created_at))
        self.project_path_label.setText(summary.path)

    def set_projects(self, summaries: Sequence[ProjectSummary], current_path: str | None) -> None:
        """Rebuild the project list. ``current_path`` marks the project that is open now."""
        current_key = path_key(current_path) if current_path else None
        self.recent_projects_list.clear()
        for summary in summaries:
            row = ProjectRow(summary, path_key(summary.path) == current_key, self.model_title(summary.model_name))
            row.open_requested.connect(self.project_open_requested)
            row.forget_requested.connect(self.project_forget_requested)
            item = QListWidgetItem()
            # Double-click and Enter open the project through the list's own activation signal.
            item.setData(Qt.ItemDataRole.UserRole, summary.path if summary.available else None)
            item.setData(Qt.ItemDataRole.UserRole + 1, f"{summary.name}\n{summary.path}".casefold())
            # A narrow width hint lets the row take the list's width and elide, instead of scrolling sideways.
            item.setSizeHint(QSize(120, row.sizeHint().height()))
            self.recent_projects_list.addItem(item)
            self.recent_projects_list.setItemWidget(item, row)
        self._apply_project_filter()

    def project_rows(self) -> list[ProjectRow]:
        """Return the row widgets in list order."""
        rows = []
        for index in range(self.recent_projects_list.count()):
            row = self.recent_projects_list.itemWidget(self.recent_projects_list.item(index))
            if isinstance(row, ProjectRow):
                rows.append(row)
        return rows

    def _apply_project_filter(self) -> None:
        needle = self.project_search_edit.text().strip().casefold()
        for index in range(self.recent_projects_list.count()):
            item = self.recent_projects_list.item(index)
            haystack = str(item.data(Qt.ItemDataRole.UserRole + 1) or "")
            item.setHidden(bool(needle) and needle not in haystack)
        has_projects = self.recent_projects_list.count() > 0
        self.recent_projects_list.setVisible(has_projects)
        self.project_search_edit.setVisible(has_projects)
        self.projects_empty_label.setVisible(not has_projects)

    # ------------------------------------------------------------------ device

    def selected_device(self) -> str:
        """Return ``auto``, ``cuda`` or ``cpu`` as chosen in the Run on card."""
        for key, button in self.device_buttons.items():
            if button.isChecked():
                return key
        return DEFAULT_DEVICE_KEY

    def set_device(self, key: str) -> None:
        """Select the processor choice without reporting it as an operator edit."""
        self.device_buttons[key if key in self.device_buttons else DEFAULT_DEVICE_KEY].setChecked(True)
        self._refresh_hardware_text()

    def set_hardware_info(self, info: HardwareInfo | None) -> None:
        """Show what the hardware check found; ``None`` means the check could not run."""
        self._hardware = info if info is not None else HardwareInfo()
        self._hardware_known = True
        self._refresh_hardware_text()

    def _refresh_hardware_text(self, notify: bool = True) -> None:
        info = self._hardware if self._hardware_known else None
        text, state = describe_hardware(info, self.selected_device())
        self.hardware_status_label.setText(text)
        _set_state(self.hardware_status_label, state)
        details = info.details() if info is not None else ""
        self.hardware_details_label.setText(details)
        self.hardware_details_label.setVisible(bool(details))
        if notify:
            self.ui_text_changed.emit()

    def selected_preset_key(self) -> str:
        """Return the chosen preset key, or ``custom`` to keep the project's own model."""
        for key, button in self.preset_buttons.items():
            if button.isChecked():
                return key
        return DEFAULT_PRESET_KEY

    def set_preset(self, key: str | None) -> None:
        """Select a preset; ``None`` shows and selects the custom-settings option."""
        resolved = key if key in self.preset_buttons and key != CUSTOM_PRESET_KEY else CUSTOM_PRESET_KEY
        self._set_custom_preset_visible(resolved == CUSTOM_PRESET_KEY)
        self.preset_buttons[resolved].setChecked(True)

    def set_training_running(self, running: bool) -> None:
        """Lock the start action while a training worker is active."""
        self._training_running = running
        self._refresh_quick_state()

    def set_last_result(self, text: str, state: str = "info") -> None:
        """Show a plain-language summary of the newest completed run, or hide it when empty."""
        self.last_result_group.setVisible(bool(text))
        self.last_result_label.setText(text)
        _set_state(self.last_result_label, state)
        self.ui_text_changed.emit()

    def can_start(self) -> bool:
        """Return whether the selected inputs are enough to start training."""
        return (
            not self._training_running
            and self._good_folder is not None
            and self._good_count >= MINIMUM_GOOD_IMAGES
        )

    def _refresh_quick_state(self) -> None:
        if self._training_running:
            text, state = "Training is running. Progress is shown on the Training page.", "info"
        elif self._good_folder is None:
            text, state = "Select the folder that contains your good (OK) images to begin.", "info"
        elif self._good_count < MINIMUM_GOOD_IMAGES:
            text, state = "This folder has too few images. At least 4 good images are needed.", "error"
        elif self._defect_folder is not None and self._defect_count == 0:
            text, state = "The defect folder contains no images. Choose another folder or clear it.", "warning"
        elif self._good_count < RECOMMENDED_GOOD_IMAGES:
            text, state = (
                "Ready to train. Fewer than 50 good images were found; more images usually give a more reliable model.",
                "warning",
            )
        elif self._defect_folder is None:
            text, state = (
                "Ready to train. Without defect images the model still trains, but detection performance is not measured.",
                "info",
            )
        else:
            text, state = "Ready to train.", "info"
        self.quick_status_label.setText(text)
        _set_state(self.quick_status_label, state)
        self.quick_start_button.setEnabled(self.can_start())
        self.clear_defect_button.setEnabled(self._defect_folder is not None and not self._training_running)
        self.ui_text_changed.emit()
