"""Home page: the three-step Quick Train workflow and project management."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from app.core.training_presets import (
    DEFAULT_PRESET_KEY,
    MINIMUM_GOOD_IMAGES,
    PRESETS,
    RECOMMENDED_GOOD_IMAGES,
)
from app.ui.action_layout import ActionLayout

CUSTOM_PRESET_KEY = "custom"


class HomePage(QWidget):
    """Landing page that trains a model from one or two image folders."""

    ui_text_changed = Signal()
    quick_inputs_changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._good_folder: Path | None = None
        self._defect_folder: Path | None = None
        self._good_count = 0
        self._defect_count = 0
        self._training_running = False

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

    def _build_project_column(self) -> QWidget:
        column = QWidget()
        column_layout = QVBoxLayout(column)
        column_layout.setContentsMargins(0, 0, 0, 0)
        column_layout.setSpacing(16)

        action_row = ActionLayout()
        self.new_project_button = QPushButton("New Project")
        self.open_project_button = QPushButton("Open Project")
        self.save_project_button = QPushButton("Save Project")
        self.save_project_button.setEnabled(False)
        action_row.addWidget(self.new_project_button)
        action_row.addWidget(self.open_project_button)
        action_row.addWidget(self.save_project_button)
        column_layout.addLayout(action_row)

        summary_group = QGroupBox("Current Project")
        summary_form = QFormLayout(summary_group)
        summary_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.project_name_label = QLabel("-")
        self.project_path_label = QLabel("-")
        self.created_date_label = QLabel("-")
        self.last_opened_label = QLabel("-")
        self.status_label = QLabel("Not trained")
        for label in (self.project_name_label, self.project_path_label):
            label.setWordWrap(True)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        summary_form.addRow("Project Name", self.project_name_label)
        summary_form.addRow("Project Path", self.project_path_label)
        summary_form.addRow("Created", self.created_date_label)
        summary_form.addRow("Last Opened", self.last_opened_label)
        summary_form.addRow("Last Training Status", self.status_label)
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

        recent_group = QGroupBox("Recent Projects")
        recent_layout = QVBoxLayout(recent_group)
        self.recent_projects_list = QListWidget()
        self.recent_projects_list.setObjectName("RecentProjectsList")
        self.recent_projects_list.setMinimumHeight(120)
        recent_layout.addWidget(self.recent_projects_list)
        column_layout.addWidget(recent_group, stretch=1)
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
        self._set_state(self.last_result_label, state)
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
        self._set_state(self.quick_status_label, state)
        self.quick_start_button.setEnabled(self.can_start())
        self.clear_defect_button.setEnabled(self._defect_folder is not None and not self._training_running)
        self.ui_text_changed.emit()

    @staticmethod
    def _set_state(label: QLabel, state: str) -> None:
        if label.property("state") == state:
            return
        label.setProperty("state", state)
        label.style().unpolish(label)
        label.style().polish(label)
