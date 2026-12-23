"""Main application window."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import sys
from typing import cast

from PySide6.QtCore import QProcess, QSize, Qt, QUrl, QElapsedTimer, QTimer, Signal
from PySide6.QtGui import QDesktopServices, QFont, QFontDatabase, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QProgressDialog,
    QMessageBox as _QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app.core.background_task import BackgroundTask, OperationCancelled
from app.core.run_snapshot import freeze_run
from app.core.dataset_manager import DatasetManager, count_supported_images
from app.core.benchmark_controller import BenchmarkController
from app.core.inference_benchmark import read_benchmark_json
from app.core.dataset_manifest import build_effective_split
from app.core.dataset_validator import DatasetValidationReport, DatasetValidator
from app.core.hardware import HardwareInfo
from app.core.image_explorer import (
    SPLIT_FINAL_TEST,
    attach_run,
    collect_folder_images,
    collect_project_images,
    read_manifest_roles,
)
from app.core.inference_controller import InferenceController
from app.core.mask_evaluation import evaluate_location
from app.core.mask_store import MaskStore, list_masks
from app.core.live_check import LiveCheckController, LiveJudgement, read_checked_area
from app.core.speed_test import SpeedTestRequest, SpeedTestResult
from app.core.speed_test_controller import SpeedTestController
from app.core.model_comparison import (
    configure_for_model,
    get_comparison_model,
    list_project_runs,
    local_time_text,
)
from app.core.model_registry import ModelExecutionMode, ModelRegistry
from app.core.preprocessing_contract import preprocessing_hash
from app.core.threshold_calibrator import ThresholdMethod
from app.core.threshold_contract import ImageThresholdOperatingPoint, PixelThresholdOperatingPoint
from app.core.project_library import (
    forget_project,
    list_projects,
    path_key,
    remember_project,
    summarize_project,
)
from app.core.project_manager import ProjectManager
from app.core.result_parser import ResultParser
from app.core.inspection_region import InspectionRegionProcessor, inspection_region_hash
from app.core.run_artifacts import (
    read_canonical_checkpoint,
    read_persisted_threshold,
    read_persisted_threshold_metadata,
    read_run_manifest,
    read_verified_inspection_region,
    read_verified_preprocessing_plan,
)
from app.core.settings_manager import SettingsManager, UiPreferences
from app.core.training_presets import DEFAULT_PRESET_KEY, apply_preset, get_preset, matching_preset
from app.core.training_controller import TrainingController
from app.models.dataset_config import DatasetRole, FolderImportMode, SUPPORTED_IMAGE_EXTENSIONS
from app.models.inspection_region import InspectionRegionConfig
from app.models.preprocessing_config import (
    LEGACY_PREPROCESSING_CONTRACT_VERSION,
    PaddingPolicy,
    PreprocessingConfig,
    ScoreAggregation,
    TilingConfig,
)
from app.models.image_preprocessing import ImagePreprocessingConfig
from app.models.preprocessing_preview import PreprocessingPreviewState
from app.models.project_config import ProjectConfig
from app.models.training_config import DeviceMode, TrainingConfig
from app.models.training_run import TrainingRun
from app.models.prediction_result import PredictionResult
from app.services.export_service import ExportService
from app.services.threshold_revision_service import ThresholdRevisionService
from app.ui.pages.compare_page import ComparePage
from app.ui.pages.config_page import ConfigPage
from app.ui.mask_editor import MaskEditorDialog
from app.ui.pages.camera_page import CameraPage
from app.ui.pages.dataset_page import DatasetPage
from app.ui.pages.explorer_page import ANY_SPLIT, ExplorerPage
from app.ui.pages.home_page import CUSTOM_PRESET_KEY, HomePage
from app.ui.pages.inference_page import InferencePage
from app.ui.pages.inspection_region_page import InspectionRegionPage
from app.ui.pages.preprocess_images_page import PreprocessImagesPage
from app.ui.pages.results_page import ResultsPage
from app.ui.pages.training_page import TrainingPage
from app.ui.localization import UiTranslator
from app.ui.styles import DARK_THEME, LIGHT_THEME, apply_theme, normalize_theme, theme_colors
from app.ui.theme_icons import MOON, SUN, theme_symbol_icon
from app.ui.window_chrome import THEME_PROPERTY, refresh_title_bars
from app.version import APP_NAME
from app.workers.hardware_probe import RESULT_PREFIX as HARDWARE_RESULT_PREFIX


class QMessageBox(_QMessageBox):
    """Translate fixed MainWindow dialog text while leaving runtime details intact."""

    @staticmethod
    def information(parent: QWidget | None, title: str, text: str, *args: object, **kwargs: object) -> _QMessageBox.StandardButton:
        return _QMessageBox.information(parent, _dialog_text(parent, title), _dialog_text(parent, text), *args, **kwargs)

    @staticmethod
    def warning(parent: QWidget | None, title: str, text: str, *args: object, **kwargs: object) -> _QMessageBox.StandardButton:
        return _QMessageBox.warning(parent, _dialog_text(parent, title), _dialog_text(parent, text), *args, **kwargs)

    @staticmethod
    def question(parent: QWidget | None, title: str, text: str, *args: object, **kwargs: object) -> _QMessageBox.StandardButton:
        return _QMessageBox.question(parent, _dialog_text(parent, title), _dialog_text(parent, text), *args, **kwargs)


def _dialog_text(parent: QWidget | None, value: str) -> str:
    translator = getattr(parent, "ui_translator", None)
    return translator.text(value) if isinstance(translator, UiTranslator) else value


SPEED_TEST_RUNNING = "The speed test is running. Wait until it has finished."


class MainWindow(QMainWindow):
    """Main application shell with left navigation."""

    PAGE_DEFINITIONS = (
        ("Home / Projects", HomePage),
        ("Camera", CameraPage),
        ("Dataset", DatasetPage),
        ("Inspection Region", InspectionRegionPage),
        ("Preprocess Images", PreprocessImagesPage),
        ("Training Configuration", ConfigPage),
        ("Training", TrainingPage),
        ("Results", ResultsPage),
        ("Image Explorer", ExplorerPage),
        ("Compare Models", ComparePage),
        ("Inference", InferencePage),
    )
    # Pages shown in Simple mode. The remaining pages hold detailed settings.
    SIMPLE_MODE_PAGES = frozenset(
        {"Home / Projects", "Camera", "Training", "Results", "Image Explorer", "Compare Models", "Inference"}
    )

    ui_preferences_changed = Signal(object)
    # Emits the remembered project folders, newest first, whenever that list changes.
    recent_projects_changed = Signal(object)

    DEVICE_TITLES = {"auto": "Auto", "cuda": "GPU", "cpu": "CPU", "gpu": "GPU"}

    def __init__(
        self,
        settings_manager: SettingsManager,
        project_manager: ProjectManager,
        ui_preferences: UiPreferences | None = None,
        recent_projects: Sequence[str] | None = None,
    ) -> None:
        super().__init__()
        initial_preferences = ui_preferences or UiPreferences()
        self._recent_project_paths: list[str] = [str(path) for path in (recent_projects or ()) if path]
        self._hardware_process: QProcess | None = None
        # The project device last mirrored to the Home page; a newer operator choice there is kept.
        self._home_device_source: tuple[str, str] | None = None
        self._theme = normalize_theme(initial_preferences.theme)
        self._advanced_mode = False
        # True while Quick Train folders were picked but not yet written to a project.
        self._quick_selection_pending = False
        self.ui_translator = UiTranslator()
        self._configure_application_font()
        self.settings_manager = settings_manager
        self.project_manager = project_manager
        self.dataset_manager = DatasetManager()
        self.dataset_validator = DatasetValidator()
        self.model_registry = ModelRegistry()
        self.training_controller = TrainingController(self)
        self.inference_controller = InferenceController(self)
        # The viewer on the Results page tests images with its own worker, so that it never
        # disturbs what the Inference page is showing.
        self.viewer_test_controller = InferenceController(self)
        self._viewer_test_error = ""
        self.speed_test_controller = SpeedTestController(self)
        self._speed_test_run_directory: Path | None = None
        self.live_check_controller = LiveCheckController(self)
        self.benchmark_controller = BenchmarkController(self)
        self.result_parser = ResultParser()
        self.export_service = ExportService()
        self.threshold_revision_service = ThresholdRevisionService()
        self.current_project: ProjectConfig | None = None
        self._background_task = None
        # Read-only work that must not block the window (image listing, run summaries), by name.
        self._quiet_tasks: dict[str, BackgroundTask] = {}
        self._quiet_requests: dict[str, tuple[object, object]] = {}
        self._explorer_source: tuple[object, ...] | None = None
        self._dataset_images_source: tuple[object, ...] | None = None
        self._dataset_check_project: str | None = None
        self._compare_source: tuple[object, ...] | None = None
        # Models still to train for a comparison, and the project's own setting to put back afterwards.
        self._comparison_queue: list[str] = []
        self._comparison_total = 0
        self._comparison_failures: list[str] = []
        self._comparison_original: TrainingConfig | None = None
        self._comparison_active = False
        self._validated_training_count = None
        self._training_clock = QElapsedTimer()
        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(1000)
        self._elapsed_timer.timeout.connect(self._update_elapsed_time)
        self._run_metrics: dict[str, str] = {}
        self._inference_run_directory: Path | None = None
        self._inference_input_path: Path | None = None
        self._benchmark_run_directory: Path | None = None
        self._benchmark_input_path: Path | None = None
        self._benchmark_json_path: Path | None = None
        self._benchmark_csv_path: Path | None = None
        self.setWindowTitle(APP_NAME)
        self.resize(1400, 900)

        splitter = QSplitter()
        self.navigation = QListWidget()
        self.navigation.setObjectName("Navigation")
        self.navigation.setMinimumWidth(190)
        self.navigation.setMaximumWidth(240)
        self.pages = QStackedWidget()
        self.page_instances: dict[str, QWidget] = {}
        self.page_scroll_areas: dict[str, QScrollArea] = {}

        for index, (title, page_type) in enumerate(self.PAGE_DEFINITIONS):
            navigation_item = QListWidgetItem(title)
            navigation_item.setSizeHint(QSize(0, 46))
            self.navigation.addItem(navigation_item)
            page = ConfigPage(self.model_registry) if page_type is ConfigPage else page_type()
            page.setObjectName("WorkspacePage")
            self.page_instances[title] = page
            page_scroll_area = self._create_page_scroll_area(page)
            self.page_scroll_areas[title] = page_scroll_area
            self.pages.addWidget(page_scroll_area)
            if index == 0:
                self.navigation.setCurrentRow(0)

        self.navigation.currentRowChanged.connect(self._set_active_page)
        splitter.addWidget(self.navigation)
        splitter.addWidget(self.pages)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([220, 1180])

        shell = QWidget()
        shell.setObjectName("AppShell")
        shell_layout = QVBoxLayout(shell)
        shell_layout.setContentsMargins(0, 0, 0, 0)
        shell_layout.setSpacing(0)
        header = QWidget()
        header.setObjectName("AppHeader")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(24, 14, 24, 14)
        brand_logo = QLabel()
        brand_logo.setObjectName("BrandLogo")
        brand_logo.setFixedSize(40, 40)
        brand_logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._set_brand_logo(brand_logo)
        brand = QLabel(APP_NAME.upper())
        brand.setObjectName("BrandTitle")
        self.workspace_title = QLabel("PROJECT WORKSPACE")
        self.workspace_title.setObjectName("WorkspaceTitle")
        # The page name repeats the highlighted navigation row, so it is the one header item that
        # may be clipped when large fonts or a narrow window leave no room for the toggles.
        self.workspace_title.setMinimumWidth(1)
        self.project_indicator = QLabel("NO PROJECT OPEN")
        self.project_indicator.setObjectName("ProjectIndicator")
        mode_toggle, self.mode_buttons = self._create_header_toggle(
            (("Simple", False), ("Advanced", True)),
            self.set_advanced_mode,
            "Simple shows only the steps needed to train. Advanced shows every setting.",
        )
        # One symbol, one click: a sun while the dark theme is shown, a moon while the light one is.
        self.theme_button = QPushButton()
        self.theme_button.setObjectName("HeaderIconButton")
        self.theme_button.setIconSize(QSize(20, 20))
        self.theme_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.theme_button.clicked.connect(self.toggle_theme)
        language_toggle, self.language_buttons = self._create_header_toggle(
            (("EN", "en"), ("日本語", "ja")),
            self.set_ui_language,
            "Display language",
        )
        header_layout.addWidget(brand_logo)
        header_layout.addSpacing(10)
        header_layout.addWidget(brand)
        header_layout.addSpacing(16)
        header_layout.addWidget(self.workspace_title)
        header_layout.addStretch(1)
        header_layout.addWidget(mode_toggle)
        header_layout.addSpacing(12)
        header_layout.addWidget(self.theme_button)
        header_layout.addSpacing(12)
        header_layout.addWidget(language_toggle)
        header_layout.addSpacing(16)
        header_layout.addWidget(self.project_indicator)
        shell_layout.addWidget(header)
        shell_layout.addWidget(splitter, stretch=1)
        workflow = QWidget()
        workflow_layout = QHBoxLayout(workflow)
        self.back_button = QPushButton("Back")
        self.continue_button = QPushButton("Continue")
        self.continue_button.setObjectName("PrimaryButton")
        workflow_layout.addWidget(self.back_button)
        workflow_layout.addStretch(1)
        workflow_layout.addWidget(self.continue_button)
        self.back_button.clicked.connect(lambda: self._step_navigation(-1))
        self.continue_button.clicked.connect(self._continue_workflow)
        shell_layout.addWidget(workflow)
        self.setCentralWidget(shell)

        self.home_page = cast(HomePage, self.page_instances["Home / Projects"])
        self.dataset_page = cast(DatasetPage, self.page_instances["Dataset"])
        self.inspection_region_page = cast(InspectionRegionPage, self.page_instances["Inspection Region"])
        self.preprocess_images_page = cast(PreprocessImagesPage, self.page_instances["Preprocess Images"])
        self.config_page = cast(ConfigPage, self.page_instances["Training Configuration"])
        self.training_page = cast(TrainingPage, self.page_instances["Training"])
        self.results_page = cast(ResultsPage, self.page_instances["Results"])
        self.inference_page = cast(InferencePage, self.page_instances["Inference"])
        self.explorer_page = cast(ExplorerPage, self.page_instances["Image Explorer"])
        self.camera_page = cast(CameraPage, self.page_instances["Camera"])
        self.camera_page.set_translator(self.ui_translator.text)
        # Several pictures a second can be saved: the project file follows when it gets quiet.
        self._camera_save_timer = QTimer(self)
        self._camera_save_timer.setSingleShot(True)
        self._camera_save_timer.setInterval(1500)
        self._camera_save_timer.timeout.connect(self._store_camera_images)
        self.compare_page = cast(ComparePage, self.page_instances["Compare Models"])
        self.results_page.set_translator(self.ui_translator.text)
        self.explorer_page.set_translator(self.ui_translator.text)
        self.dataset_page.set_translator(self.ui_translator.text)
        self.compare_page.set_translator(self.ui_translator.text)
        self.home_page.model_title = self._model_title
        self.home_page.ui_text_changed.connect(self._retranslate_ui)
        self.config_page.ui_text_changed.connect(self._retranslate_ui)
        self.preprocess_images_page.ui_text_changed.connect(self._retranslate_ui)
        self.inference_page.ui_text_changed.connect(self._retranslate_ui)
        self.results_page.ui_text_changed.connect(self._retranslate_ui)
        self.results_page.ui_text_changed.connect(self._refresh_home_result_summary)
        self._connect_actions()
        self.ui_translator.language_changed.connect(self._retranslate_ui)
        self._sync_header_toggles()
        self.set_advanced_mode(initial_preferences.advanced_mode, notify=False)
        self.set_ui_language(initial_preferences.language, notify=False)
        self._retranslate_ui()
        self._set_active_page(0)
        self._refresh_project_views()

    # ----------------------------------------------------- display preferences

    def _create_header_toggle(self, options, on_selected, tooltip: str) -> tuple[QWidget, dict[object, QPushButton]]:
        """Build a two-segment switch whose every option is one click away."""
        container = QWidget()
        container.setToolTip(tooltip)
        container_layout = QHBoxLayout(container)
        container_layout.setContentsMargins(0, 0, 0, 0)
        container_layout.setSpacing(0)
        group = QButtonGroup(container)
        group.setExclusive(True)
        buttons: dict[object, QPushButton] = {}
        for index, (label, value) in enumerate(options):
            button = QPushButton(label)
            button.setObjectName("HeaderToggle")
            button.setCheckable(True)
            button.setProperty("segment", "first" if index == 0 else "last")
            button.setToolTip(tooltip)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(lambda _checked=False, selected=value: on_selected(selected))
            group.addButton(button)
            container_layout.addWidget(button)
            buttons[value] = button
        return container, buttons

    def _sync_header_toggles(self) -> None:
        """Show the active language, theme and workflow mode on the header switches."""
        for buttons, active in (
            (self.language_buttons, self.ui_translator.language),
            (self.mode_buttons, self._advanced_mode),
        ):
            for value, button in buttons.items():
                button.setChecked(value == active)
        dark = self._theme == DARK_THEME
        self.theme_button.setIcon(theme_symbol_icon(SUN if dark else MOON, theme_colors(self._theme)["text"]))
        hint = "Switch to light theme" if dark else "Switch to dark theme"
        self.theme_button.setToolTip(hint)
        self.theme_button.setAccessibleName(self.ui_translator.text(hint))
        self.ui_translator.apply(self.theme_button)

    def ui_preferences(self) -> UiPreferences:
        """Return the display choices currently in effect."""
        return UiPreferences(
            language=self.ui_translator.language,
            theme=self._theme,
            advanced_mode=self._advanced_mode,
        )

    @property
    def theme(self) -> str:
        """Return the active color theme name."""
        return self._theme

    @property
    def advanced_mode(self) -> bool:
        """Return whether every detailed settings page is shown."""
        return self._advanced_mode

    def set_ui_language(self, language: str, notify: bool = True) -> None:
        """Switch the display language without changing project or model data."""
        changed = language != self.ui_translator.language
        self.ui_translator.set_language(language)
        self._sync_header_toggles()
        if changed and notify:
            self.ui_preferences_changed.emit(self.ui_preferences())

    def toggle_theme(self) -> None:
        """Switch to the other color theme."""
        self.set_theme(LIGHT_THEME if self._theme == DARK_THEME else DARK_THEME)

    def set_theme(self, theme: str, notify: bool = True) -> None:
        """Switch between the dark and light color themes."""
        resolved = normalize_theme(theme)
        changed = resolved != self._theme
        self._theme = resolved
        application = QApplication.instance()
        if application is not None:
            application.setProperty(THEME_PROPERTY, resolved)
            apply_theme(application, resolved)
            refresh_title_bars(application, resolved)
        for page in self.page_instances.values():
            page.update()
        self._sync_header_toggles()
        if changed and notify:
            self.ui_preferences_changed.emit(self.ui_preferences())

    def set_advanced_mode(self, enabled: bool, notify: bool = True) -> None:
        """Show every settings page (Advanced) or only the steps needed to train (Simple)."""
        enabled = bool(enabled)
        changed = enabled != self._advanced_mode
        self._advanced_mode = enabled
        for index, (title, _page_type) in enumerate(self.PAGE_DEFINITIONS):
            self.navigation.item(index).setHidden(not enabled and title not in self.SIMPLE_MODE_PAGES)
        self.results_page.set_advanced_mode(enabled)
        self.inference_page.set_advanced_mode(enabled)
        current_item = self.navigation.currentItem()
        if current_item is None or current_item.isHidden():
            self.navigation.setCurrentRow(0)
        self._sync_header_toggles()
        self._set_active_page(self.navigation.currentRow())
        if changed and notify:
            self.ui_preferences_changed.emit(self.ui_preferences())

    def _show_page(self, title: str) -> None:
        """Open a page by its permanent title, revealing it when Simple mode hides it."""
        index = next(row for row, (page_title, _page_type) in enumerate(self.PAGE_DEFINITIONS) if page_title == title)
        if self.navigation.item(index).isHidden():
            self.set_advanced_mode(True)
        self.navigation.setCurrentRow(index)

    def _visible_row(self, start: int, step: int) -> int | None:
        """Return the nearest visible navigation row from ``start`` in direction ``step``."""
        row = start + step
        while 0 <= row < self.navigation.count():
            if not self.navigation.item(row).isHidden():
                return row
            row += step
        return None

    def _step_navigation(self, step: int) -> None:
        row = self._visible_row(self.navigation.currentRow(), step)
        if row is not None:
            self.navigation.setCurrentRow(row)

    def show_dependency_error(self, message: str, details: str = "") -> None:
        """Show a friendly dependency error."""
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.Critical)
        dialog.setWindowTitle(self.ui_translator.text("Missing Dependencies"))
        dialog.setText(self.ui_translator.text(message))
        if details:
            dialog.setDetailedText(details)
        dialog.exec()

    def _configure_application_font(self) -> None:
        """Load a Windows font when PySide does not discover system fonts itself."""
        # Offscreen Qt on Windows may not discover CJK fallback fonts.
        for fallback in ("NotoSansJP-VF.ttf", "meiryo.ttc"):
            font_path = Path("C:/Windows/Fonts") / fallback
            if font_path.is_file():
                QFontDatabase.addApplicationFont(str(font_path))
        for font_name in ("segoeui.ttf", "arial.ttf"):
            font_path = Path("C:/Windows/Fonts") / font_name
            if not font_path.is_file():
                continue
            font_id = QFontDatabase.addApplicationFont(str(font_path))
            if font_id < 0:
                continue
            font_families = QFontDatabase.applicationFontFamilies(font_id)
            if font_families:
                self.setFont(QFont(font_families[0], 10))
                return

    @staticmethod
    def _set_brand_logo(logo_label: QLabel) -> None:
        """Load the packaged AIGAIKAN brand mark into the application header."""
        logo_path = Path(__file__).resolve().parents[1] / "resources" / "icons" / "00_brand_logo.png"
        logo = QPixmap(str(logo_path))
        if not logo.isNull():
            logo_label.setPixmap(
                logo.scaled(
                    36,
                    36,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )

    @staticmethod
    def _create_page_scroll_area(page: QWidget) -> QScrollArea:
        """Wrap a workspace page so its controls remain available at any viewport height."""
        scroll_area = QScrollArea()
        scroll_area.setObjectName("PageScrollArea")
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QScrollArea.Shape.NoFrame)
        page.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        scroll_area.viewport().setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        scroll_area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
            if isinstance(page, PreprocessImagesPage)
            else Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll_area.setWidget(page)
        return scroll_area

    def _connect_actions(self) -> None:
        self.home_page.new_project_button.clicked.connect(self._create_project)
        self.home_page.open_project_button.clicked.connect(self._choose_project_to_open)
        self.home_page.save_project_button.clicked.connect(self._save_project)
        self.home_page.recent_projects_list.itemActivated.connect(self._open_recent_project)
        self.home_page.project_open_requested.connect(lambda path: self._open_project_path(Path(path)))
        self.home_page.project_forget_requested.connect(self._forget_project)
        self.home_page.open_project_folder_button.clicked.connect(self._open_project_folder)
        self.home_page.select_good_button.clicked.connect(lambda: self._choose_quick_folder(DatasetRole.OK_TRAIN))
        self.home_page.select_defect_button.clicked.connect(lambda: self._choose_quick_folder(DatasetRole.NG_TEST))
        self.home_page.clear_defect_button.clicked.connect(lambda: self.home_page.set_defect_folder(None))
        self.home_page.quick_start_button.clicked.connect(self._start_quick_training)
        self.home_page.advanced_settings_button.clicked.connect(self._open_advanced_settings)
        self.home_page.view_results_button.clicked.connect(lambda: self._show_page("Results"))
        self.home_page.test_images_button.clicked.connect(self._show_results_for_new_images)

        for role_name, widgets in self.dataset_page.role_widgets.items():
            role = DatasetRole(role_name)
            import_button = cast(QPushButton, widgets["import_button"])
            browse_button = cast(QPushButton, widgets["browse_button"])
            import_button.clicked.connect(lambda _checked=False, selected_role=role: self._choose_dataset_folder(selected_role))
            browse_button.clicked.connect(lambda _checked=False, selected_role=role: self._open_dataset_folder(selected_role))
        self.dataset_page.validate_button.clicked.connect(self._validate_dataset_async)
        self.dataset_page.clear_button.clicked.connect(self._clear_dataset)
        self.dataset_page.refresh_requested.connect(lambda: self._refresh_dataset_images(force=True))
        self.inspection_region_page.save_button.clicked.connect(self._save_inspection_region)
        self.preprocess_images_page.profile_save_requested.connect(self._save_image_preprocessing_profile)
        self.preprocess_images_page.preview_state_changed.connect(self._save_preprocessing_preview_state)

        self.config_page.save_button.clicked.connect(lambda: self._save_training_config(show_dialog=True))
        self.config_page.load_button.clicked.connect(self._refresh_config_page)
        self.config_page.reset_button.clicked.connect(self._reset_training_config)
        self.config_page.model_combo.currentIndexChanged.connect(self._update_model_action)
        self.config_page.model_combo.currentIndexChanged.connect(self._update_estimated_training_steps)
        self.config_page.batch_size_spin.valueChanged.connect(self._update_estimated_training_steps)
        self.config_page.max_epochs_spin.valueChanged.connect(self._update_estimated_training_steps)
        self.config_page.target_training_steps_spin.valueChanged.connect(self._update_estimated_training_steps)
        self.config_page.seed_spin.valueChanged.connect(self._sync_split_seed_on_initial_edit)
        self.config_page.model_combo.currentIndexChanged.connect(self._refresh_preprocessing_geometry)
        self.config_page.padding_policy_combo.currentIndexChanged.connect(self._refresh_preprocessing_geometry)
        self.config_page.custom_right_padding_spin.valueChanged.connect(self._refresh_preprocessing_geometry)
        self.config_page.custom_bottom_padding_spin.valueChanged.connect(self._refresh_preprocessing_geometry)
        self.config_page.tiling_check.toggled.connect(self._refresh_preprocessing_geometry)

        self.results_page.browse_export_directory_button.clicked.connect(self._choose_model_export_directory)
        self.results_page.load_completed_run_requested.connect(self._choose_results_run)
        self.results_page.export_model_button.clicked.connect(self._export_model)
        self.results_page.export_csv_button.clicked.connect(self._export_results_csv)
        self.results_page.export_json_button.clicked.connect(self._export_results_json)
        self.results_page.open_folder_button.clicked.connect(self._open_results_folder)
        self.results_page.compare_button.clicked.connect(lambda: self._show_page("Compare Models"))
        self.results_page.predictions_changed.connect(self._refresh_location_result)
        self.results_page.explore_images_requested.connect(self._explore_final_test_images)
        self.explorer_page.refresh_requested.connect(lambda: self._refresh_explorer(force=True))
        self.explorer_page.paint_requested.connect(self._open_mask_editor)
        self.dataset_page.paint_requested.connect(self._open_mask_editor)
        self.camera_page.paint_requested.connect(self._open_mask_editor)
        self.camera_page.create_project_requested.connect(self._create_camera_project)
        self.camera_page.picture_saved.connect(lambda kind, _path: self._camera_image_changed(kind, 1))
        self.camera_page.picture_deleted.connect(lambda kind, _path: self._camera_image_changed(kind, -1))
        self.camera_page.train_requested.connect(self._show_training_choices)
        self.camera_page.page_shown.connect(self._refresh_live_check_model)
        self.camera_page.check_start_requested.connect(self._start_live_check)
        self.camera_page.check_stop_requested.connect(self.live_check_controller.stop)
        self.camera_page.check_picture_ready.connect(self.live_check_controller.ask)
        self.live_check_controller.ready.connect(self.camera_page.check_is_ready)
        self.live_check_controller.judged.connect(self._live_picture_judged)
        self.live_check_controller.failed.connect(self.camera_page.fail_check)
        self.compare_page.refresh_requested.connect(lambda: self._refresh_compare_page(force=True))
        self.compare_page.train_models_requested.connect(self._start_model_comparison)
        self.compare_page.cancel_queue_requested.connect(self._stop_model_comparison_after_current)
        self.compare_page.use_run_requested.connect(lambda path: self._use_compared_run(Path(path)))
        self.results_page.threshold_revision_requested.connect(self._apply_threshold_revision)
        self.results_page.decision_preview_requested.connect(self._preview_deployment_threshold_effect)

        self.training_page.start_button.clicked.connect(self._start_training)
        self.training_page.cancel_button.clicked.connect(self.training_controller.cancel)
        self.training_page.open_log_button.clicked.connect(self._open_project_logs)
        self.training_controller.stage_changed.connect(self._update_training_stage)
        self.training_controller.progress_changed.connect(self._update_training_progress)
        self.training_controller.stage_progress_changed.connect(self._update_training_stage_progress)
        self.training_controller.log_message.connect(self._append_training_log)
        self.training_controller.metric_emitted.connect(self._record_metric)
        self.training_controller.completed.connect(self._training_completed)
        self.training_controller.failed.connect(self._training_failed)
        self.training_controller.cancelled.connect(self._training_cancelled)
        self.training_controller.running_changed.connect(self._set_training_running)

        self.inference_page.load_run_button.clicked.connect(self._choose_inference_run)
        self.inference_page.select_image_button.clicked.connect(self._choose_inference_image)
        self.inference_page.select_folder_button.clicked.connect(self._choose_inference_folder)
        self.inference_page.run_inference_button.clicked.connect(self._start_inference)
        self.inference_page.cancel_inference_button.clicked.connect(self.inference_controller.cancel)
        self.inference_page.export_csv_button.clicked.connect(self._export_inference_csv)
        self.inference_page.export_ng_images_button.clicked.connect(self._export_inference_ng_images)
        self.inference_page.decision_revision_save_requested.connect(self._save_inference_decision_revision)
        self.inference_controller.log_message.connect(self._append_inference_log)
        self.inference_controller.progress_changed.connect(self.inference_page.set_progress)
        self.inference_controller.prediction_emitted.connect(self._record_inference_prediction)
        self.inference_controller.completed.connect(self._inference_completed)
        self.inference_controller.failed.connect(self._inference_failed)
        self.inference_controller.running_changed.connect(self.inference_page.set_running)
        viewer = self.results_page.viewer
        viewer.test_image_requested.connect(self._choose_viewer_test_image)
        viewer.test_folder_requested.connect(self._choose_viewer_test_folder)
        viewer.test_camera_requested.connect(self._open_live_check)
        viewer.path_dropped.connect(self._start_viewer_test)
        viewer.cancel_requested.connect(self.viewer_test_controller.cancel)
        self.viewer_test_controller.progress_changed.connect(viewer.set_test_progress)
        self.viewer_test_controller.prediction_emitted.connect(viewer.add_tested_prediction)
        self.viewer_test_controller.completed.connect(lambda _directory: viewer.finish_test())
        self.viewer_test_controller.failed.connect(self._viewer_test_failed)
        self.viewer_test_controller.log_message.connect(self._viewer_test_log)
        self.viewer_test_controller.running_changed.connect(self._viewer_test_running_changed)
        speed_test = self.results_page.speed_test
        speed_test.start_requested.connect(self._start_speed_test)
        speed_test.stop_requested.connect(self.speed_test_controller.cancel)
        self.speed_test_controller.progress_changed.connect(speed_test.set_progress)
        self.speed_test_controller.completed.connect(self._speed_test_completed)
        self.speed_test_controller.failed.connect(speed_test.fail)
        self.speed_test_controller.stopped.connect(speed_test.stopped)
        self.inference_page.benchmark_select_run_button.clicked.connect(self._choose_benchmark_run)
        self.inference_page.benchmark_select_image_button.clicked.connect(self._choose_benchmark_image)
        self.inference_page.benchmark_select_folder_button.clicked.connect(self._choose_benchmark_folder)
        self.inference_page.start_benchmark_button.clicked.connect(self._start_benchmark)
        self.inference_page.cancel_benchmark_button.clicked.connect(self.benchmark_controller.cancel)
        self.inference_page.export_benchmark_json_button.clicked.connect(lambda: self._export_benchmark_artifact("json"))
        self.inference_page.export_benchmark_csv_button.clicked.connect(lambda: self._export_benchmark_artifact("csv"))
        self.benchmark_controller.log_message.connect(self._append_inference_log)
        self.benchmark_controller.progress_changed.connect(self.inference_page.set_progress)
        self.benchmark_controller.completed.connect(self._benchmark_completed)
        self.benchmark_controller.failed.connect(self._benchmark_failed)
        self.benchmark_controller.running_changed.connect(self.inference_page.set_benchmark_running)

    def _create_project(self) -> None:
        name, accepted = QInputDialog.getText(self, "New Project", "Project name")
        if not accepted:
            return
        try:
            project = self.project_manager.create_project(name)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Could Not Create Project", str(exc))
            return
        self._set_current_project(project)

    def _choose_project_to_open(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self,
            "Open Project",
            str(self._default_dialog_directory()),
        )
        if selected:
            self._open_project_path(Path(selected))

    def _open_recent_project(self, item: QListWidgetItem) -> None:
        path = item.data(Qt.ItemDataRole.UserRole)
        if path:
            self._open_project_path(Path(str(path)))

    def _open_project_path(self, path: Path) -> None:
        try:
            project = self.project_manager.load_project(path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Could Not Open Project", str(exc))
            return
        self._set_current_project(project)

    def _set_current_project(self, project: ProjectConfig) -> None:
        if self.training_controller.is_busy() or self._background_task is not None:
            return
        self._validated_training_count = None
        self.current_project = project
        self.results_page.set_default_export_directory(project.root_path)
        self._add_recent_project(project)
        self._refresh_project_views()

    # ------------------------------------------------------------ quick train

    def _choose_quick_folder(self, role: DatasetRole) -> None:
        """Pick the good or defect folder on the Home page and count its images off the UI thread."""
        is_good = role is DatasetRole.OK_TRAIN
        current = self.home_page.good_folder() if is_good else self.home_page.defect_folder()
        start = current if current is not None and current.is_dir() else self._default_dialog_directory()
        title = "Select the folder of good images" if is_good else "Select the folder of defect images"
        selected = QFileDialog.getExistingDirectory(self, self.ui_translator.text(title), str(start))
        if not selected:
            return
        folder = Path(selected)

        def operation(cancelled, progress):
            return count_supported_images(folder, cancelled)

        def done(image_count):
            self._quick_selection_pending = True
            if is_good:
                self.home_page.set_good_folder(folder, image_count)
            else:
                self.home_page.set_defect_folder(folder, image_count)

        self._run_background("Checking folder", operation, done)

    def _quick_project_name(self, good_folder: Path) -> str:
        """Return an unused project name derived from the selected image folder."""
        generic = {"ok", "good", "normal", "train", "training", "images", "image", "ok_train", "data", "dataset"}
        name = good_folder.name
        if name.casefold() in generic and good_folder.parent.name:
            name = good_folder.parent.name
        name = "".join(character if character.isalnum() or character in "-_ " else "_" for character in name).strip()
        name = name or "Project"
        candidate = name
        suffix = 2
        while (self.project_manager.default_root / candidate).exists():
            candidate = f"{name}_{suffix}"
            suffix += 1
        return candidate

    def _apply_quick_dataset(self, project: ProjectConfig) -> bool:
        """Write the Home page folders to ``project`` by reference; return whether anything changed."""
        changed = False
        selections = (
            (DatasetRole.OK_TRAIN, self.home_page.good_folder(), self.home_page.good_image_count()),
            (DatasetRole.NG_TEST, self.home_page.defect_folder(), self.home_page.defect_image_count()),
        )
        for role, folder, image_count in selections:
            configured = project.dataset.folders[role]
            if folder is None:
                if configured.path:
                    self.dataset_manager.clear(project.dataset, role)
                    changed = True
                continue
            current = configured.resolved_path()
            if current is not None and os.path.normcase(os.path.abspath(current)) == os.path.normcase(
                os.path.abspath(folder)
            ):
                continue
            # The operator's folder is used in place: nothing is copied and nothing in it is modified.
            self.dataset_manager.clear(project.dataset, role)
            self.dataset_manager.assign_folder(project.dataset, role, folder, FolderImportMode.REFERENCE)
            configured.image_count = image_count
            changed = True
        return changed

    def _start_quick_training(self) -> None:
        """Train from the Home page: create the project if needed, apply folders and model, then start."""
        if self.training_controller.is_busy() or self._background_task is not None:
            return
        good_folder = self.home_page.good_folder()
        if good_folder is None or not self.home_page.can_start():
            QMessageBox.information(
                self, "Good Images Needed", "Select a folder with at least 4 good images first."
            )
            return
        # Read before a project is created: showing a new project resets the Home page to its values.
        selected_device = DeviceMode(self.home_page.selected_device())
        project = self.current_project
        if project is None:
            try:
                project = self.project_manager.create_project(self._quick_project_name(good_folder))
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Could Not Create Project", str(exc))
                return
            self._quick_selection_pending = True
            self._set_current_project(project)
        preset_key = self.home_page.selected_preset_key()
        training = project.training
        if preset_key != CUSTOM_PRESET_KEY:
            training = apply_preset(project.training, get_preset(preset_key))
        # The Run on choice is the only other setting Quick Train writes; it is an existing project field.
        training = replace(training, device=selected_device)
        dataset_changed = self._apply_quick_dataset(project)
        if dataset_changed or training != project.training:
            project.training = training
            self._validated_training_count = None
            self._mark_retraining_required()
        self._quick_selection_pending = False
        self._refresh_dataset_page()
        self._refresh_config_page()
        self._show_page("Training")
        self._start_training()

    def _refresh_quick_train_panel(self) -> None:
        """Mirror the open project's folders and model choice on the Home page."""
        project = self.current_project
        if project is None:
            return
        device_source = (path_key(project.project_path), project.training.device.value)
        if device_source != self._home_device_source:
            self._home_device_source = device_source
            if not self._quick_selection_pending:
                self.home_page.set_device(project.training.device.value)
        train_folder = project.dataset.folders[DatasetRole.OK_TRAIN]
        if not train_folder.path:
            if not self._quick_selection_pending:
                self.home_page.set_good_folder(None)
                self.home_page.set_defect_folder(None)
                self.home_page.set_preset(DEFAULT_PRESET_KEY)
            return
        self._quick_selection_pending = False
        defect_folder = project.dataset.folders[DatasetRole.NG_TEST]
        self.home_page.set_good_folder(Path(train_folder.path), self._known_image_count(train_folder))
        if defect_folder.path:
            self.home_page.set_defect_folder(Path(defect_folder.path), self._known_image_count(defect_folder))
        else:
            self.home_page.set_defect_folder(None)
        preset = matching_preset(project.training)
        self.home_page.set_preset(preset.key if preset is not None else None)

    @staticmethod
    def _known_image_count(folder) -> int:
        """Return the validated image count, counting once for a project that never stored one."""
        if folder.image_count > 0:
            return folder.image_count
        path = folder.resolved_path()
        if path is None or not path.is_dir():
            return 0
        try:
            return count_supported_images(path)
        except OSError:
            return 0

    def _refresh_home_result_summary(self) -> None:
        """Show the plain-language verdict of the displayed run on the Home page."""
        self.home_page.set_last_result(self.results_page.result_summary_source, self.results_page.result_summary_state)

    def _open_advanced_settings(self) -> None:
        """Reveal every settings page and open the first one."""
        self.set_advanced_mode(True)
        self._show_page("Dataset")

    def _choose_model_export_directory(self) -> None:
        default_directory = self.results_page.export_directory()
        if default_directory is None:
            default_directory = self.current_project.root_path if self.current_project else self._default_dialog_directory()
        selected = QFileDialog.getExistingDirectory(self, "Select Model Export Folder", str(default_directory))
        if selected:
            self.results_page.export_directory_edit.setText(selected)

    def _choose_results_run(self) -> None:
        """Load a completed run explicitly when current project settings have since changed."""
        if self.current_project is None:
            QMessageBox.information(self, "No Project", "Open a project before selecting a completed training run.")
            return
        selected = QFileDialog.getExistingDirectory(
            self,
            "Select Completed Training Run",
            str(self.current_project.root_path / "runs"),
        )
        if not selected:
            return
        run_directory = Path(selected).expanduser().resolve()
        runs_directory = (self.current_project.root_path / "runs").resolve()
        if not run_directory.is_relative_to(runs_directory):
            QMessageBox.warning(self, "Invalid Training Run", "Select a completed run from this project's runs folder.")
            return
        try:
            read_canonical_checkpoint(run_directory)
            read_persisted_threshold_metadata(run_directory)
            read_verified_inspection_region(run_directory)
            if read_verified_preprocessing_plan(run_directory) is None:
                raise ValueError("The selected run does not contain a verified preprocessing plan required for deployment export.")
            run = self.result_parser.read_training_run(run_directory / "results.json")
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.warning(self, "Invalid Training Run", f"Could not load the completed run: {exc}")
            return
        self.results_page.set_training_run(run)
        self._display_active_threshold_revision(run_directory)

    def _export_model(self) -> None:
        project = self.current_project
        if project is None:
            QMessageBox.information(self, "No Project", "Open a project before exporting a model.")
            return
        run_directory = self.results_page.current_run_directory
        if run_directory is None:
            QMessageBox.information(self, "No Training Run", "Complete or load a training run before exporting a model.")
            return
        export_directory = self.results_page.export_directory() or project.root_path
        try:
            report = self.export_service.export_model(
                run_directory,
                export_directory,
                self.results_page.selected_export_formats(),
            )
        except (OSError, ValueError, RuntimeError) as exc:
            QMessageBox.warning(self, "Model Export Failed", str(exc))
            return

        exported_lines = [f"{result.export_format.upper()}: {result.exported_path}" for result in report.exported]
        if report.target_report is not None:
            import json
            target = json.loads(report.target_report.read_text(encoding="utf-8"))
            exported_lines.append(f"AIGAIKAN target: {target['status']} (report: {report.target_report})")
            self.results_page.metric_labels["AIGAIKAN Compatibility"].setText(target['status'])
        if report.package_directory is not None:
            exported_lines.insert(0, f"Deployment package: {report.package_directory}")
        failure_lines = [f"{export_format.upper()}: {message}" for export_format, message in report.failures.items()]
        message = "\n".join([*exported_lines, *failure_lines])
        if report.exported and report.failures:
            QMessageBox.warning(self, "Model Export Partially Completed", message)
        elif report.exported:
            QMessageBox.information(self, "Model Export Completed", message)
        else:
            QMessageBox.warning(self, "Model Export Failed", message or "No model formats were exported.")
        if self.results_page.current_run is not None:
            self.results_page.current_run.export_status = "Partial" if report.failures and report.exported else (
                "Exported" if report.exported else "Failed"
            )
            if report.exported:
                self.results_page.current_run.metrics["Export Size (bytes)"] = sum(
                    result.exported_path.stat().st_size for result in report.exported
                )
            parity_formats = ", ".join(result.export_format.upper() for result in report.exported)
            self.results_page.current_run.anomalib_export_parity_status = (
                f"Validated with Anomalib deployment inferencer: {parity_formats}"
                if parity_formats
                else "Not validated"
            )
            self.result_parser.write_training_run(
                run_directory / "results.json",
                self.results_page.current_run,
            )
            self.results_page.set_training_run(self.results_page.current_run)

    def _apply_threshold_revision(
        self,
        existing_revision_id: str,
        image_threshold: float,
        pixel_mask_enabled: bool,
        pixel_threshold: float,
    ) -> None:
        """Create or select an immutable decision revision and display its regenerated predictions."""
        run_directory = self.results_page.current_run_directory
        current_run = self.results_page.current_run
        if run_directory is None or current_run is None:
            QMessageBox.information(self, "No Training Run", "Complete or load a training run before changing decisions.")
            return
        try:
            if existing_revision_id:
                revision = self.threshold_revision_service.activate_revision(run_directory, existing_revision_id)
            else:
                score_semantic = str(
                    current_run.threshold_metadata.get(
                        "score_semantic",
                        "anomalib_postprocessed_pred_score_v1",
                    )
                )
                revision = self.threshold_revision_service.create_revision(
                    run_directory,
                    ImageThresholdOperatingPoint(image_threshold, score_semantic),
                    PixelThresholdOperatingPoint(pixel_mask_enabled, pixel_threshold),
                    operator_note=self.results_page.operator_note(),
                )
            revised_predictions = self.result_parser.read_predictions_csv(revision.predictions_path)
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.warning(self, "Threshold Revision Failed", str(exc))
            return
        self.results_page.display_threshold_revision(
            revision.revision_path.stem,
            revision.image_operating_point.threshold,
            revision.pixel_operating_point.active_threshold,
            revised_predictions,
        )

    def _preview_deployment_threshold_effect(self, proposed_threshold: float) -> None:
        """Preview a proposed decision revision against persisted scores without model execution."""
        run_directory = self.results_page.current_run_directory
        current_run = self.results_page.current_run
        if run_directory is None or current_run is None:
            return
        score_semantic = str(current_run.threshold_metadata.get("score_semantic", ""))
        try:
            preview = self.threshold_revision_service.preview_decision_threshold(
                run_directory,
                proposed_threshold,
                score_semantic,
            )
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.warning(self, "Deployment Threshold Preview Failed", str(exc))
            return
        self.results_page.display_decision_preview(preview)

    def _export_results_csv(self) -> None:
        run = self.results_page.current_run
        if run is None:
            QMessageBox.information(self, "No Training Run", "Complete or load a training run before exporting results.")
            return
        selected, _ = QFileDialog.getSaveFileName(
            self,
            "Export Results CSV",
            str(self._default_dialog_directory() / f"{run.run_name}_predictions.csv"),
            "CSV Files (*.csv)",
        )
        if selected:
            self.result_parser.export_predictions_csv(Path(selected), self.results_page.filtered_predictions())

    def _export_results_json(self) -> None:
        run = self.results_page.current_run
        if run is None:
            QMessageBox.information(self, "No Training Run", "Complete or load a training run before exporting results.")
            return
        selected, _ = QFileDialog.getSaveFileName(
            self,
            "Export Results JSON",
            str(self._default_dialog_directory() / f"{run.run_name}_results.json"),
            "JSON Files (*.json)",
        )
        if selected:
            try:
                self.result_parser.write_training_run(Path(selected), self._displayed_results_export_run(run))
            except (OSError, ValueError, TypeError) as exc:
                QMessageBox.warning(self, "Could Not Export Results", str(exc))

    def _displayed_results_export_run(self, run: TrainingRun) -> TrainingRun:
        """Return a detached export view when the Results page displays a selected threshold revision."""
        revision_id = self.results_page.active_threshold_revision_id
        if not revision_id:
            return run
        run_directory = self.results_page.current_run_directory
        if run_directory is None:
            raise ValueError("The active threshold revision has no completed run directory.")
        revision = self.threshold_revision_service.read_active_revision(run_directory)
        if revision is None or revision.revision_path.stem != revision_id:
            raise ValueError("The displayed threshold revision is not the active immutable revision.")
        metadata = dict(run.threshold_metadata)
        image_operating_point = revision.image_operating_point.to_dict()
        metadata.update(
            {
                "threshold_value": image_operating_point["threshold"],
                "threshold_raw": image_operating_point["threshold"],
                "threshold_deployed": image_operating_point["threshold"],
                "score_semantic": image_operating_point["score_semantic"],
                "decision_comparator": image_operating_point["comparator"],
                "pixel_operating_point": revision.pixel_operating_point.to_dict(),
                "threshold_revision": revision_id,
            }
        )
        return replace(
            run,
            predictions=self.results_page.displayed_predictions(),
            threshold_metadata=metadata,
            evaluation_revision_id=revision_id,
        )

    def _open_results_folder(self) -> None:
        directory = self.results_page.current_run_directory
        if directory is None:
            QMessageBox.information(self, "No Training Run", "Complete or load a training run before opening results.")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory)))

    # -------------------------------------------------- explorer and comparison

    def _run_quietly(self, name: str, operation, on_success) -> None:
        """Run read-only work on a thread without blocking the window.

        One task runs per ``name``; a newer request cancels the running one and replaces its result.
        """
        running = self._quiet_tasks.get(name)
        if running is not None:
            self._quiet_requests[name] = (operation, on_success)
            running.cancel()
            return
        task = BackgroundTask(operation, self)
        self._quiet_tasks[name] = task

        def deliver(result: object) -> None:
            if name not in self._quiet_requests and self._quiet_tasks.get(name) is task:
                on_success(result)

        def finished() -> None:
            if self._quiet_tasks.get(name) is task:
                del self._quiet_tasks[name]
            task.deleteLater()
            pending = self._quiet_requests.pop(name, None)
            if pending is not None:
                self._run_quietly(name, *pending)

        task.succeeded.connect(deliver)
        task.finished.connect(finished)
        task.start()

    def wait_for_background_reads(self, timeout_ms: int = 10000) -> bool:
        """Process events until explorer/comparison reads have been delivered (tests and screenshots)."""
        clock = QElapsedTimer()
        clock.start()
        while self._quiet_tasks or self._quiet_requests:
            if clock.elapsed() > timeout_ms:
                return False
            QApplication.processEvents()
            QApplication.sendPostedEvents()
        return True

    def _stop_background_reads(self) -> None:
        self._quiet_requests.clear()
        for task in list(self._quiet_tasks.values()):
            task.cancel()
            task.wait(5000)
        self._quiet_tasks.clear()
        self.explorer_page.stop()
        self.dataset_page.stop()
        self.viewer_test_controller.cancel()
        self.speed_test_controller.cancel()
        self.camera_page.stop_check()
        self.live_check_controller.stop()
        self.camera_page.stop()
        if self._camera_save_timer.isActive():
            self._camera_save_timer.stop()
            self._store_camera_images()
        self.results_page.viewer.stop()

    # ----------------------------------------------------- camera and masks

    CAMERA_ROLES = {"ok": DatasetRole.OK_TRAIN, "ng": DatasetRole.NG_TEST}

    def enable_cameras(self) -> None:
        """Let the Camera page look for cameras when it is shown.

        ``app/main.py`` calls this; a window made by a test never opens a camera of the PC.
        """
        self.camera_page.cameras_enabled = True

    def _camera_folder(self, project: ProjectConfig, role: DatasetRole) -> Path:
        """Return the folder new pictures go to: the project's folder for this role."""
        return project.dataset.folders[role].resolved_path() or project.root_path / "dataset" / role.value

    def _refresh_camera_page(self) -> None:
        project = self.current_project
        if project is None:
            self.camera_page.set_project(None)
            self._refresh_live_check_model()
            return
        folders = {kind: self._camera_folder(project, role) for kind, role in self.CAMERA_ROLES.items()}
        counts = {kind: self._known_image_count(project.dataset.folders[role]) for kind, role in self.CAMERA_ROLES.items()}
        self.camera_page.set_project(project.root_path, project.name, folders, counts)
        self._refresh_live_check_model()

    def _create_camera_project(self, name: str) -> None:
        try:
            project = self.project_manager.create_project(name)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, self.ui_translator.text("Could Not Create Project"), str(exc))
            return
        self._set_current_project(project)

    def _camera_image_changed(self, kind: str, difference: int) -> None:
        """A picture was added to the project or deleted: keep its folder and its count up to date."""
        project = self.current_project
        if project is None:
            return
        role = self.CAMERA_ROLES[kind]
        folder = project.dataset.folders[role]
        if not folder.path:
            folder.path = str(self._camera_folder(project, role))
            folder.import_mode = FolderImportMode.REFERENCE
        folder.image_count = max(self.camera_page.counts()[kind], 0)
        self._validated_training_count = None
        self._camera_save_timer.start()

    def _store_camera_images(self) -> None:
        if self.current_project is None:
            return
        self._save_project(show_dialog=False)
        self._refresh_dataset_page()
        self._refresh_quick_train_panel()
        self._refresh_project_summary()
        self._explorer_source = None

    def _show_training_choices(self) -> None:
        """Go to the Quick Train panel, which already shows the folders the camera filled."""
        if self._camera_save_timer.isActive():
            self._camera_save_timer.stop()
            self._store_camera_images()
        self._show_page("Home / Projects")

    def _masks_folder(self, project: ProjectConfig) -> Path:
        return project.dataset.folders[DatasetRole.MASKS].resolved_path() or project.root_path / "dataset" / "masks"

    def _open_mask_editor(self, start: Path | None = None) -> None:
        """Paint the defect areas of the project's NG images, beginning with ``start``."""
        project = self.current_project
        if project is None:
            return
        images: list[Path] = []
        for role in (DatasetRole.NG_TEST, DatasetRole.NG_VALIDATION):
            images += [path for path in list_masks(project.dataset.folders[role].resolved_path()) if path not in images]
        if self._camera_save_timer.isActive():  # pictures just taken are part of the project already
            self._camera_save_timer.stop()
            self._store_camera_images()
        store = MaskStore(self._masks_folder(project), project.root_path / "mask_backups")
        dialog = MaskEditorDialog(images, store, self.ui_translator.text, start=start, parent=self)
        dialog.mask_saved.connect(lambda _image: self._mask_was_painted(project))
        dialog.exec()
        self._dataset_images_source = None
        self._explorer_source = None
        self._refresh_dataset_page()
        self._refresh_visible_data_page()
        self._refresh_location_result()

    def _mask_was_painted(self, project: ProjectConfig) -> None:
        """The first painted mask gives the project its mask folder."""
        folder = project.dataset.folders[DatasetRole.MASKS]
        path = self._masks_folder(project)
        folder.image_count = len(list_masks(path))
        if not folder.path:
            folder.path = str(path)
            folder.import_mode = FolderImportMode.REFERENCE
        if project is self.current_project:
            self._save_project(show_dialog=False)

    def _refresh_location_result(self) -> None:
        """Compare the displayed run's heat maps with the project's masks, off the UI thread."""
        page, project = self.results_page, self.current_project
        run_directory = page.current_run_directory
        page.set_location_result(None)
        if project is None or run_directory is None:
            return
        predictions = page.displayed_predictions()
        folder = self._masks_folder(project)

        def operation(cancelled, _progress):
            processor = InspectionRegionProcessor(read_verified_inspection_region(run_directory))
            result = evaluate_location(predictions, folder, processor.apply_mask, cancelled)
            if cancelled():
                raise OperationCancelled()
            return result

        self._run_quietly(
            "defect_location",
            operation,
            lambda result: page.current_run_directory == run_directory and page.set_location_result(result),
        )

    def _refresh_explorer(self, force: bool = False) -> None:
        """List the project's images with the displayed run's split and results, off the UI thread."""
        project = self.current_project
        if project is None:
            self._explorer_source = None
            self.explorer_page.set_images([], empty_reason="Open or create a project to see its images.")
            return
        run = self.results_page.current_run
        run_directory = self.results_page.current_run_directory
        predictions = self.results_page.displayed_predictions()
        source = (
            path_key(project.project_path),
            tuple((role.value, folder.path) for role, folder in project.dataset.folders.items()),
            str(run_directory or ""),
            tuple((item.source_path, item.predicted_label, item.threshold) for item in predictions),
        )
        if not force and source == self._explorer_source:
            return
        self._explorer_source = source
        dataset = deepcopy(project.dataset)
        run_title = (
            f"{self._model_title(run.model_name)}  {local_time_text(run.run_date)}"
            if run is not None and run_directory is not None
            else ""
        )

        def operation(cancelled, _progress):
            images = collect_project_images(dataset, cancelled)
            if cancelled():
                raise OperationCancelled()
            if run_directory is None:
                return images
            return attach_run(images, read_manifest_roles(run_directory), predictions)

        def done(images) -> None:
            if self.current_project is project:
                self.explorer_page.set_images(images, run_title)

        self._run_quietly("explorer", operation, done)

    def _explore_final_test_images(self) -> None:
        """Open the Image Explorer on the images the displayed run was tested with."""
        self.explorer_page.set_filters(split=SPLIT_FINAL_TEST if self.results_page.current_run else ANY_SPLIT)
        self._show_page("Image Explorer")

    # ------------------------------------------------ viewer on the Results page

    def _show_results_for_new_images(self) -> None:
        """Open the Results page with its viewer ready for new images (Home: Test New Images)."""
        self.results_page.show_new_images()
        self._show_page("Results")
        self.page_scroll_areas["Results"].ensureWidgetVisible(self.results_page.viewer.test_image_button)

    def _viewer_test_directory(self) -> str:
        """Return where the file dialog of the viewer opens: next to the last tested image."""
        last = getattr(self, "_viewer_test_input", None)
        if last is not None:
            folder = last if last.is_dir() else last.parent
            if folder.is_dir():
                return str(folder)
        return str(self._default_dialog_directory())

    def _choose_viewer_test_image(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            self.ui_translator.text("Select an Image to Test"),
            self._viewer_test_directory(),
            f"{self.ui_translator.text('Images')} (*.bmp *.jpeg *.jpg *.png *.tif *.tiff)",
        )
        if selected:
            self._start_viewer_test(Path(selected))

    def _choose_viewer_test_folder(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self, self.ui_translator.text("Select a Folder of Images to Test"), self._viewer_test_directory()
        )
        if selected:
            self._start_viewer_test(Path(selected))

    def _viewer_test_problem(self, run_directory: Path) -> str:
        """Return why the displayed run cannot test images now, or an empty string.

        Only what is quick to check is checked here.  The worker verifies the checkpoint, the
        threshold and the preprocessing itself and refuses to run when any of them is wrong.
        """
        if self.training_controller.is_busy():
            return "Wait until training has finished, then test images."
        if self.speed_test_controller.is_busy():
            return SPEED_TEST_RUNNING
        if self.viewer_test_controller.is_busy() or self.inference_controller.is_busy():
            return "The model is already testing images. Wait until it has finished."
        try:
            run_region = read_verified_inspection_region(run_directory)
        except (OSError, ValueError, TypeError):
            return "This run is incomplete, so it cannot test images. Train the model again."
        if self.current_project is not None and inspection_region_hash(run_region) != inspection_region_hash(
            self.current_project.inspection_region
        ):
            return "The inspection region changed after this model was trained. Train the model again to test images."
        return ""

    def _start_viewer_test(self, input_path: Path) -> None:
        """Judge ``input_path`` (an image or a folder) with the run shown on the Results page."""
        viewer = self.results_page.viewer
        run_directory = self.results_page.current_run_directory
        if run_directory is None or not viewer.can_test():
            return
        problem = self._viewer_test_problem(run_directory)
        if problem:
            viewer.show_blocked(problem)
            return
        self._viewer_test_input = Path(input_path)
        self._viewer_test_error = ""
        viewer.begin_test()
        # Keep the progress and the Stop button in view while the model works.
        self.page_scroll_areas["Results"].ensureWidgetVisible(viewer.status_label, 10, 10)
        try:
            self.viewer_test_controller.start(run_directory, Path(input_path))
        except Exception as exc:  # noqa: BLE001 - shown in the viewer instead of a dialog
            viewer.fail_test(str(exc))
            viewer.set_running(False)

    # -------------------------------------------- live picture and trained model

    def _refresh_live_check_model(self) -> None:
        """The Camera page uses the run shown on the Results page, like every other test of a model."""
        run = self.results_page.current_run
        usable = run is not None and self.results_page.current_run_directory is not None
        self.camera_page.set_check_model(f"{self._model_title(run.model_name)} ({local_time_text(run.run_date)})" if usable else "")

    def _open_live_check(self) -> None:
        """Go from the Results page to the live picture and start checking it."""
        self._show_page("Camera")
        self.camera_page.start_check()

    def _start_live_check(self) -> None:
        """Check the live picture with the run shown on the Results page."""
        run_directory = self.results_page.current_run_directory
        if run_directory is None or self.live_check_controller.is_busy():
            return
        problem = self._viewer_test_problem(run_directory) or (
            "The benchmark on the Inference page is running. Wait until it has finished." if self.benchmark_controller.is_busy() else ""
        )
        if problem:
            self.camera_page.show_check_note(problem)
            return
        try:
            area = read_checked_area(run_directory)
            if self.camera_page.begin_check(self.live_check_controller, area):
                self.live_check_controller.start(run_directory, area)
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            self.camera_page.fail_check(str(exc))

    def _live_picture_judged(self, judgement: LiveJudgement) -> None:
        self.camera_page.show_judgement(judgement, self.live_check_controller.rate)

    # ---------------------------------------------------- speed test on Results

    def _speed_test_problem(self) -> str:
        """Return why a speed test cannot start now. Anything else using the GPU would falsify it."""
        if self.training_controller.is_busy():
            return "Wait until training has finished, then test the speed."
        if self.viewer_test_controller.is_busy() or self.inference_controller.is_busy():
            return "The model is already testing images. Wait until it has finished."
        if self.benchmark_controller.is_busy():
            return "The benchmark on the Inference page is running. Wait until it has finished."
        return ""

    def _tell_speed_test_is_running(self) -> None:
        """Explain why nothing else may use the model now: it would make the measured times wrong."""
        text = self.ui_translator.text
        QMessageBox.information(self, text("Speed Test"), text(SPEED_TEST_RUNNING))

    def _start_speed_test(self, request: SpeedTestRequest) -> None:
        """Time the run shown on the Results page on this PC."""
        panel = self.results_page.speed_test
        run_directory = self.results_page.current_run_directory
        if run_directory is None or self.speed_test_controller.is_busy():
            return
        problem = self._speed_test_problem()
        if problem:
            panel.show_blocked(problem)
            return
        self._speed_test_run_directory = run_directory
        panel.begin()
        self.speed_test_controller.start(run_directory, request)

    def _speed_test_completed(self, result: SpeedTestResult) -> None:
        if self.results_page.current_run_directory == self._speed_test_run_directory:
            self.results_page.speed_test.finish(result)
        else:
            # Another run is displayed by now: the result is stored with the run it belongs to.
            self.results_page.speed_test.finish_for_other_run()

    def _viewer_test_log(self, level: str, message: str) -> None:
        if level == "error" and message.strip():
            self._viewer_test_error = message.strip().splitlines()[-1]

    def _viewer_test_failed(self, message: str, _details: str) -> None:
        self.results_page.viewer.fail_test(message)

    def _viewer_test_running_changed(self, running: bool) -> None:
        viewer = self.results_page.viewer
        viewer.set_running(running)
        if not running and viewer.test_state() == "failed" and self._viewer_test_error and not viewer.status_text().endswith(
            self._viewer_test_error
        ):
            # The worker ended without saying why: show the last error line of its log.
            viewer.fail_test(self._viewer_test_error)

    def _refresh_compare_page(self, force: bool = False) -> None:
        """Read the summaries of the project's completed runs, off the UI thread."""
        project = self.current_project
        self.compare_page.set_project_open(project is not None)
        if project is None:
            self._compare_source = None
            self.compare_page.set_runs([])
            return
        root = project.root_path
        try:
            listing = tuple(
                sorted((str(path), path.stat().st_mtime_ns) for path in (root / "runs").glob("*/results.json"))
            )
        except OSError:
            listing = ()
        source = (path_key(project.project_path), listing)
        if not force and source == self._compare_source:
            return
        self._compare_source = source

        def done(runs) -> None:
            if self.current_project is project:
                self.compare_page.set_runs(runs)

        self._run_quietly("compare", lambda _cancelled, _progress: list_project_runs(root), done)

    def _start_model_comparison(self, model_keys: list[str]) -> None:
        """Train the chosen models one after another on the project's current images and split."""
        project = self.current_project
        if project is None:
            QMessageBox.information(self, "No Project", "Create or open a project before comparing models.")
            return
        if self._comparison_active or self.training_controller.is_busy() or self._background_task is not None:
            return
        if not project.dataset.folders[DatasetRole.OK_TRAIN].path:
            QMessageBox.information(
                self, "Good Images Needed", "Choose the good images on the Home page before comparing models."
            )
            return
        try:
            keys = [get_comparison_model(key).key for key in model_keys]
        except ValueError as exc:
            QMessageBox.warning(self, "Could Not Compare Models", str(exc))
            return
        if not keys:
            return
        self._comparison_original = deepcopy(project.training)
        self._comparison_queue = keys
        self._comparison_total = len(keys)
        self._comparison_failures = []
        self._comparison_active = True
        self._train_next_comparison_model()

    def _train_next_comparison_model(self) -> None:
        project = self.current_project
        if not self._comparison_active:
            return
        if project is None or self._comparison_original is None or not self._comparison_queue:
            self._finish_model_comparison()
            return
        model = get_comparison_model(self._comparison_queue.pop(0))
        position = self._comparison_total - len(self._comparison_queue)
        project.training = configure_for_model(self._comparison_original, model)
        self._refresh_config_page()
        self.compare_page.set_queue_state(
            True, f"Training model {position}/{self._comparison_total}: {model.title}"
        )
        self._show_page("Training")
        self._start_training()

    def _stop_model_comparison_after_current(self) -> None:
        """Drop the models not started yet; the one being trained finishes normally."""
        if not self._comparison_active:
            return
        self._comparison_queue.clear()
        self.compare_page.set_queue_state(True, "Stopping after the model that is being trained...")

    def _training_not_started(self) -> None:
        """A training request ended before the worker started (invalid data, cancelled preparation)."""
        if self._comparison_active:
            self._finish_model_comparison(stopped=True)

    def _finish_model_comparison(self, stopped: bool = False) -> None:
        """End the comparison queue and put the project's own model setting back."""
        if not self._comparison_active:
            return
        self._comparison_active = False
        self._comparison_queue.clear()
        project = self.current_project
        original = self._comparison_original
        self._comparison_original = None
        if project is not None and original is not None and project.training != original:
            project.training = original
            self._save_project(show_dialog=False)
            self._refresh_config_page()
            self._refresh_quick_train_panel()
        if stopped:
            status = "Comparison stopped. Completed models are listed below."
        elif self._comparison_failures:
            status = "Comparison finished. Could not train: " + ", ".join(self._comparison_failures)
        else:
            status = "Comparison finished."
        self.compare_page.set_queue_state(False, status)
        self._refresh_compare_page(force=True)
        self._show_page("Compare Models")

    def _use_compared_run(self, run_directory: Path) -> None:
        """Make a compared run the project's model: show it, test with it and train it again by default."""
        project = self.current_project
        if project is None or self._comparison_active or self.training_controller.is_busy():
            return
        try:
            run_directory = run_directory.expanduser().resolve()
            if not run_directory.is_relative_to((project.root_path / "runs").resolve()):
                raise ValueError("The run does not belong to this project.")
            run = self.result_parser.read_training_run(run_directory / "results.json")
            trained = TrainingConfig.from_dict(json.loads((run_directory / "config.json").read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            QMessageBox.warning(self, "Could Not Use This Model", str(exc))
            return
        if run.inspection_region_hash != inspection_region_hash(
            project.inspection_region
        ) or not self._run_uses_project_preprocessing(run_directory, run, project):
            QMessageBox.warning(
                self,
                "Could Not Use This Model",
                "This run was trained with a different inspection region or preprocessing than the project "
                "has now. Train the model again to use it.",
            )
            return
        # Only the model identity is copied; device, seeds, threshold and acceptance settings stay.
        project.training = replace(
            project.training,
            model_name=trained.model_name,
            batch_size=trained.batch_size,
            max_epochs=trained.max_epochs,
            target_training_steps=trained.target_training_steps,
            dinomaly_encoder_id=trained.dinomaly_encoder_id,
            superadd_backbone_id=trained.superadd_backbone_id,
            superadd_precision=trained.superadd_precision,
        )
        project.selected_run = run_directory.name
        project.last_training_status = "Completed"
        self._inference_run_directory = None
        self._save_project(show_dialog=False)
        self._refresh_project_views()
        self._show_page("Results")

    def _add_recent_project(self, project: ProjectConfig) -> None:
        """Remember the project so it is listed again the next time the application starts."""
        remembered = remember_project(self._recent_project_paths, project.project_path)
        if remembered != self._recent_project_paths:
            self._recent_project_paths = remembered
            self.recent_projects_changed.emit(list(remembered))

    def _forget_project(self, project_path: str) -> None:
        """Drop a project whose folder is gone from the list. No files are touched."""
        remembered = forget_project(self._recent_project_paths, project_path)
        if remembered != self._recent_project_paths:
            self._recent_project_paths = remembered
            self.recent_projects_changed.emit(list(remembered))
        self._refresh_project_summary()

    def _open_project_folder(self) -> None:
        if self.current_project is not None and self.current_project.root_path.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.current_project.root_path)))

    def _model_title(self, model_name: str) -> str:
        """Return the operator-facing name of a stored model key."""
        try:
            return self.model_registry.get(model_name).display_name
        except (KeyError, ValueError):
            return model_name or "-"

    def _refresh_project_summary(self) -> None:
        """Show the open project and the project list on the Home page."""
        project = self.current_project
        current = summarize_project(project) if project is not None else None
        self.home_page.set_current_project(current)
        summaries = list_projects(self.project_manager.default_root, self._recent_project_paths)
        if current is not None:
            # The open project is shown from memory: its newest status may not be on disk yet.
            current_key = path_key(current.path)
            summaries = [current] + [item for item in summaries if path_key(item.path) != current_key]
        self.home_page.set_projects(summaries, current.path if current is not None else None)
        self._retranslate_ui()

    def _save_project(self, show_dialog: bool = True) -> None:
        if self.current_project is None:
            QMessageBox.information(self, "No Project", "Create or open a project first.")
            return
        try:
            self.project_manager.save_project(self.current_project)
        except OSError as exc:
            QMessageBox.warning(self, "Could Not Save Project", str(exc))
            return
        if show_dialog:
            QMessageBox.information(self, "Project Saved", "Project settings were saved.")

    def _refresh_project_views(self) -> None:
        project = self.current_project
        self.project_indicator.setText("NO PROJECT OPEN" if project is None else project.name.upper())
        self._refresh_dataset_page()
        self._refresh_camera_page()
        self._refresh_quick_train_panel()
        self._refresh_project_summary()
        self._refresh_inspection_region_page()
        self._refresh_config_page()
        self._refresh_preprocess_images_page()
        self._load_latest_results(project)
        self._load_default_inference_run(project)
        self._refresh_home_result_summary()
        self._refresh_visible_data_page()
        self._retranslate_ui()

    def _refresh_visible_data_page(self) -> None:
        """Reload the Image Explorer or Compare Models page when it is the one on screen."""
        row = self.navigation.currentRow()
        title = self.PAGE_DEFINITIONS[row][0] if 0 <= row < len(self.PAGE_DEFINITIONS) else ""
        if title == "Image Explorer":
            self._refresh_explorer()
        elif title == "Camera":
            self._refresh_camera_page()
        elif title == "Dataset":
            self._refresh_dataset_images()
        elif title == "Compare Models":
            self._refresh_compare_page()
        else:
            self.compare_page.set_project_open(self.current_project is not None)

    @staticmethod
    def _default_dialog_directory() -> Path:
        """Return a familiar starting directory for dialogs without a project path."""
        home_directory = Path.home()
        documents_directory = home_directory / "Documents"
        return documents_directory if documents_directory.is_dir() else home_directory

    def _continue_workflow(self):
        if self.current_project is None:
            self._create_project()
        else:
            self._step_navigation(1)

    def _set_active_page(self, index: int) -> None:
        """Keep the workspace header aligned with the selected navigation page."""
        page_changed = self.pages.currentIndex() != index
        self.pages.setCurrentIndex(index)
        if 0 <= index < len(self.PAGE_DEFINITIONS):
            self.workspace_title.setText(self.ui_translator.text(self.PAGE_DEFINITIONS[index][0]).upper())
        if page_changed and hasattr(self, "compare_page"):
            self._refresh_visible_data_page()
        if hasattr(self, "continue_button"):
            self.back_button.setEnabled(self._visible_row(index, -1) is not None)
            self.continue_button.setEnabled(self.current_project is None or self._visible_row(index, 1) is not None)
            self.ui_translator.set_button_text(self.continue_button, "Create Project" if self.current_project is None else "Continue")

    def _retranslate_ui(self) -> None:
        """Refresh static visible UI text for the active display language."""
        for index, (title, _page_type) in enumerate(self.PAGE_DEFINITIONS):
            self.navigation.item(index).setText(self.ui_translator.text(title))
        self.ui_translator.apply(self)
        if hasattr(self, "compare_page"):
            self.dataset_page.retranslate()
            self.explorer_page.retranslate()
            self.camera_page.retranslate()
            self.compare_page.retranslate()
            self.results_page.retranslate()
        self._set_active_page(self.navigation.currentRow())

    def _run_background(self, title, operation, on_success, on_failure=None):
        """Run ``operation`` on a thread behind a progress dialog; ``on_failure`` runs if it does not succeed."""
        if self._background_task is not None and self._background_task.isRunning():
            return
        label = self.ui_translator.text(title)
        dialog = QProgressDialog(label, self.ui_translator.text("Cancel"), 0, 0, self)
        dialog.setWindowTitle(label)
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        dialog.setMinimumDuration(0)
        dialog.setAutoClose(False)
        task = BackgroundTask(operation, self)
        self._background_task = task
        dialog.canceled.connect(task.cancel)
        task.progress.connect(lambda current, total: (dialog.setRange(0, total), dialog.setValue(current)) if total else dialog.setLabelText(f"{label}: {current}"))
        task.succeeded.connect(on_success)
        task.failed.connect(lambda message: QMessageBox.warning(self, title, message))
        if on_failure is not None:
            task.failed.connect(lambda _message: on_failure())
            task.cancelled.connect(on_failure)
        self.pages.setEnabled(False)
        task.finished.connect(lambda: self.pages.setEnabled(True))
        task.finished.connect(dialog.close)
        task.finished.connect(task.deleteLater)
        task.finished.connect(lambda: setattr(self, "_background_task", None))
        dialog.show()
        task.start()

    def closeEvent(self, event):
        if self._background_task is not None or self.training_controller.is_busy():
            if self._background_task is not None:
                self._background_task.cancel()
            self.training_controller.cancel()
            event.ignore()
            return
        self._stop_background_reads()
        self._stop_hardware_probe()
        super().closeEvent(event)

    # --------------------------------------------------------- hardware check

    def start_hardware_probe(self) -> None:
        """Check for a usable GPU in a short-lived process and show the answer on the Home page.

        ``app/main.py`` calls this once after the window is shown.  PyTorch is never imported into
        the window's own process, so start-up is not delayed and no GPU memory is held.
        """
        if self._hardware_process is not None:
            return
        process = QProcess(self)
        process.setProcessChannelMode(QProcess.ProcessChannelMode.SeparateChannels)
        process.finished.connect(self._hardware_probe_finished)
        process.errorOccurred.connect(self._hardware_probe_failed)
        self._hardware_process = process
        process.start(sys.executable, ["-m", "app.workers.hardware_probe"])

    def set_hardware_info(self, info: HardwareInfo | None) -> None:
        """Show a hardware check result on the Home page."""
        self.home_page.set_hardware_info(info)
        self.results_page.speed_test.set_current_gpu(info.gpu_name if info is not None and info.gpu_usable else "")

    def _hardware_probe_finished(self, _exit_code: int = 0, _exit_status: object = None) -> None:
        process = self._hardware_process
        if process is None:
            return
        output = bytes(process.readAllStandardOutput().data()).decode("utf-8", errors="replace")
        self._hardware_process = None
        process.deleteLater()
        self.set_hardware_info(self.parse_hardware_probe_output(output))

    def _hardware_probe_failed(self, error: QProcess.ProcessError) -> None:
        if error != QProcess.ProcessError.FailedToStart or self._hardware_process is None:
            return
        self._hardware_process.deleteLater()
        self._hardware_process = None
        self.set_hardware_info(None)

    def _stop_hardware_probe(self) -> None:
        process = self._hardware_process
        if process is None:
            return
        self._hardware_process = None
        process.finished.disconnect(self._hardware_probe_finished)
        process.errorOccurred.disconnect(self._hardware_probe_failed)
        process.kill()
        process.waitForFinished(2000)

    @staticmethod
    def parse_hardware_probe_output(output: str) -> HardwareInfo | None:
        """Return the result the probe process printed, or ``None`` when it printed none."""
        for line in reversed(output.splitlines()):
            if line.startswith(HARDWARE_RESULT_PREFIX):
                try:
                    return HardwareInfo.from_dict(json.loads(line[len(HARDWARE_RESULT_PREFIX) :]))
                except ValueError:
                    return None
        return None

    @staticmethod
    def _inspect_dataset(candidate, cancelled=lambda: False, progress=lambda current, total: None):
        report = DatasetValidator(cancelled, progress).validate(candidate.dataset, candidate.inspection_region)
        if cancelled(): raise OperationCancelled()
        try:
            split = build_effective_split(candidate.dataset, candidate.training.split_seed)
            report.stats["effective_split"] = {"counts": split.counts(), "seed": split.seed, "method": split.evaluation_method}
        except ValueError as exc:
            report.stats["effective_split"] = {"error": str(exc)}
        return report

    def _validate_dataset_async(self):
        project = self.current_project
        if project is None:
            return
        candidate = deepcopy(project)
        def operation(cancelled, progress):
            report = self._inspect_dataset(candidate, cancelled, progress)
            if cancelled(): raise OperationCancelled()
            return report
        def done(report):
            if self.current_project is project:
                self._apply_validation_report(report)
                self.dataset_page.show_check_tab()
        self._run_background("Validating dataset", operation, done)

    def _apply_validation_report(self, report):
        split = report.stats.get("effective_split", {})
        counts = split.get("counts")
        if counts:
            self._validated_training_count = counts["training"]["ok"]
            self.dataset_page.set_effective_split(counts, split["seed"], split["method"])
        else:
            self._validated_training_count = None
            self.dataset_page.set_effective_split(None, error=str(split.get("error", "Not validated")))
        self._update_dataset_metadata(report)
        self.dataset_page.set_validation_rows([(issue.level, issue.role, issue.message, issue.path)
                                              for issue in [*report.errors, *report.warnings]])
        self.dataset_page.set_validation_summary(len(report.errors), len(report.warnings))
        self._save_project(show_dialog=False)
        self._refresh_dataset_page()
        self._refresh_inspection_region_page()

    def _choose_dataset_folder(self, role: DatasetRole) -> None:
        project = self.current_project
        if project is None:
            QMessageBox.information(self, "No Project", "Create or open a project before selecting data folders.")
            return
        selected = QFileDialog.getExistingDirectory(self, f"Select {role.value} folder", str(project.root_path))
        if not selected:
            return
        source = Path(selected)
        import_mode = (
            FolderImportMode.COPY
            if self.dataset_page.import_mode_combo.currentIndex() == 0
            else FolderImportMode.REFERENCE
        )
        candidate = deepcopy(project)
        def operation(cancelled, progress):
            destination = project.root_path / "dataset" / role.value
            assigned_path = self.project_manager.import_dataset_folder(
                source, destination, copy_files=import_mode is FolderImportMode.COPY,
                cancelled=cancelled, progress=progress)
            self.dataset_manager.assign_folder(candidate.dataset, role, assigned_path, import_mode)
            # Once the copy commits, deliver the mapping even if cancellation was requested late.
            report = self._inspect_dataset(candidate)
            return candidate.dataset, report
        def done(result):
            if self.current_project is project:
                project.dataset, report = result
                self._mark_retraining_required()
                self._apply_validation_report(report)
        self._run_background("Importing dataset", operation, done)

    def _open_dataset_folder(self, role: DatasetRole) -> None:
        project = self.current_project
        if project is None:
            return
        path = project.dataset.folders[role].resolved_path()
        if path is None or not path.is_dir():
            QMessageBox.information(self, "Folder Not Available", "No existing folder is selected for this dataset role.")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.resolve())))

    def _clear_dataset(self) -> None:
        if self.current_project is None:
            return
        self.dataset_manager.clear(self.current_project.dataset)
        self._mark_retraining_required()
        self._save_project(show_dialog=False)
        self.dataset_page.clear_validation()
        self._refresh_dataset_page()
        self._refresh_inspection_region_page()

    def _validate_dataset(self, show_dialog: bool) -> DatasetValidationReport | None:
        project = self.current_project
        if project is None:
            if show_dialog:
                QMessageBox.information(self, "No Project", "Create or open a project before validating data.")
            return None
        report = self.dataset_validator.validate(project.dataset, project.inspection_region)
        self._update_dataset_metadata(report)
        rows = [
            (issue.level, issue.role, issue.message, issue.path)
            for issue in [*report.errors, *report.warnings]
        ]
        self.dataset_page.set_validation_rows(rows)
        self.dataset_page.set_validation_summary(len(report.errors), len(report.warnings))
        try:
            split = build_effective_split(project.dataset, project.training.split_seed)
            self.dataset_page.set_effective_split(split.counts(), split.seed, split.evaluation_method)
        except ValueError as exc:
            self.dataset_page.set_effective_split(None, error=str(exc))
        self._save_project(show_dialog=False)
        self._refresh_dataset_page()
        self._refresh_inspection_region_page()
        if show_dialog:
            if report.is_valid:
                QMessageBox.information(self, "Dataset Ready", "The selected dataset is ready for training.")
            else:
                QMessageBox.warning(self, "Dataset Needs Attention", "Resolve the listed errors before training.")
        return report

    def _update_dataset_metadata(self, report: DatasetValidationReport) -> None:
        if self.current_project is None:
            return
        invalid_messages = {"Unsupported file type", "Corrupt image"}
        for role, folder in self.current_project.dataset.folders.items():
            stats = report.stats.get(role.value, {})
            folder.image_count = int(stats.get("image_count", 0))
            folder.typical_resolution = str(stats.get("typical_resolution", ""))
            folder.color_mode = str(stats.get("color_mode", ""))
            folder.invalid_image_count = sum(
                1
                for issue in report.errors
                if issue.role == role.value and issue.message in invalid_messages
            )
            thumbnail_paths = stats.get("thumbnail_paths", [])
            folder.thumbnail_paths = [str(path) for path in thumbnail_paths] if isinstance(thumbnail_paths, list) else []

    def _refresh_dataset_page(self) -> None:
        project = self.current_project
        # A check result belongs to the project it was made for.
        check_project = path_key(project.project_path) if project is not None else None
        if check_project != self._dataset_check_project:
            self._dataset_check_project = check_project
            self.dataset_page.clear_validation()
            self.dataset_page.set_project_open(False)  # drop the other project's image list
        for role_name, widgets in self.dataset_page.role_widgets.items():
            folder = project.dataset.folders[DatasetRole(role_name)] if project else None
            cast(QLabel, widgets["path"]).setText(folder.path if folder and folder.path else "-")
            cast(QLabel, widgets["count"]).setText(str(folder.image_count) if folder else "0")
            cast(QLabel, widgets["invalid"]).setText(str(folder.invalid_image_count) if folder else "0")
            cast(QLabel, widgets["resolution"]).setText(folder.typical_resolution if folder and folder.typical_resolution else "-")
            cast(QLabel, widgets["color"]).setText(folder.color_mode if folder and folder.color_mode else "-")
        self.dataset_page.set_project_open(project is not None)
        self.dataset_page.update_folder_summaries()
        # The folders may hold other files now: list them again, at once when the page is on screen.
        self._dataset_images_source = None
        if self.pages.currentWidget() is self.page_scroll_areas.get("Dataset"):
            self._refresh_dataset_images()

    def _refresh_dataset_images(self, force: bool = False) -> None:
        """List the images of every dataset folder for the Dataset page tabs, off the UI thread."""
        project = self.current_project
        if project is None:
            self._dataset_images_source = None
            self.dataset_page.set_project_open(False)
            return
        source = (
            path_key(project.project_path),
            tuple((role.value, folder.path) for role, folder in project.dataset.folders.items()),
        )
        if not force and source == self._dataset_images_source:
            return
        self._dataset_images_source = source
        dataset = deepcopy(project.dataset)
        self.dataset_page.set_images_loading()

        def operation(cancelled, _progress):
            folders = collect_folder_images(dataset, cancelled)
            if cancelled():
                raise OperationCancelled()
            return folders

        def done(folders) -> None:
            if self.current_project is project:
                self.dataset_page.set_folder_images(folders)

        self._run_quietly("dataset_images", operation, done)

    def _refresh_inspection_region_page(self) -> None:
        """Load configured original images into the ROI editor without changing project data."""
        project = self.current_project
        source_paths: list[Path] = []
        if project is not None:
            for role, folder in project.dataset.folders.items():
                if role is DatasetRole.MASKS:
                    continue
                directory = folder.resolved_path()
                if directory is not None and directory.is_dir():
                    source_paths.extend(
                        path.resolve()
                        for path in directory.rglob("*")
                        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
                    )
        self.inspection_region_page.set_inspection_region(
            project.inspection_region if project is not None else InspectionRegionConfig()
        )
        self.inspection_region_page.set_dataset_images(tuple(dict.fromkeys(sorted(source_paths))))

    def _refresh_preprocess_images_page(self) -> None:
        """Load project Good images as the default non-mutating preprocessing preview source."""
        project = self.current_project
        if project is None:
            self.preprocess_images_page.set_context(
                project_root=self._default_dialog_directory(),
                preprocessing=PreprocessingConfig(),
                inspection_region=InspectionRegionConfig(),
                model_id="patchcore",
                project_good_paths=(),
                preview_state=PreprocessingPreviewState(),
            )
            return
        good_directory = project.dataset.folders[DatasetRole.OK_TRAIN].resolved_path()
        good_paths = (
            tuple(
                path.resolve()
                for path in sorted(good_directory.rglob("*"), key=lambda item: str(item).casefold())
                if path.is_file() and path.suffix.casefold() in SUPPORTED_IMAGE_EXTENSIONS
            )
            if good_directory is not None and good_directory.is_dir()
            else ()
        )
        self.preprocess_images_page.set_context(
            project_root=project.root_path,
            preprocessing=project.preprocessing,
            inspection_region=project.inspection_region,
            model_id=project.training.model_name,
            project_good_paths=good_paths,
            preview_state=project.preprocessing_preview,
        )

    def _save_preprocessing_preview_state(self, state: object) -> None:
        """Persist preview-only navigation without changing the frozen model input policy."""
        if self.current_project is None or not isinstance(state, PreprocessingPreviewState):
            return
        self.current_project.preprocessing_preview = state
        self._save_project(show_dialog=False)

    def _save_image_preprocessing_profile(self, profile: object) -> None:
        """Freeze explicit image operations into the editable project policy and invalidate prior runs."""
        project = self.current_project
        if project is None or not isinstance(profile, ImagePreprocessingConfig):
            return
        try:
            profile.validate()
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Preprocessing Profile", str(exc))
            return
        previous_hash = preprocessing_hash(project.preprocessing)
        updated_preprocessing = replace(project.preprocessing, image_preprocessing=profile)
        if preprocessing_hash(updated_preprocessing) == previous_hash:
            self.preprocess_images_page.set_status("Preprocessing profile is unchanged.")
            return
        project.preprocessing = updated_preprocessing
        self._mark_retraining_required()
        self._save_project(show_dialog=False)
        self._refresh_config_page()
        self._refresh_preprocess_images_page()
        QMessageBox.information(
            self,
            "Preprocessing Profile Saved",
            "Image preprocessing changed. Train and calibrate a new run before using inference.",
        )

    def _save_inspection_region(self) -> None:
        project = self.current_project
        if project is None:
            QMessageBox.information(self, "No Project", "Create or open a project before saving an inspection ROI.")
            return
        try:
            inspection_region = self.inspection_region_page.inspection_region()
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Inspection ROI", str(exc))
            return
        roi_errors = [
            issue
            for issue in self.dataset_validator.validate(project.dataset, inspection_region).errors
            if issue.role == "inspection_region"
        ]
        if roi_errors:
            QMessageBox.warning(self, "Invalid Inspection ROI", "\n".join(issue.message for issue in roi_errors[:3]))
            return
        previous_hash = inspection_region_hash(project.inspection_region)
        project.inspection_region = inspection_region
        if inspection_region_hash(inspection_region) != previous_hash:
            self._mark_retraining_required()
        self._save_project(show_dialog=False)
        self._refresh_project_views()
        QMessageBox.information(self, "Inspection ROI Saved", "The fixed inspection region was saved to the project.")

    def _save_training_config(self, show_dialog: bool, show_errors: bool | None = None) -> bool:
        show_errors = show_dialog if show_errors is None else show_errors
        project = self.current_project
        if project is None:
            if show_dialog:
                QMessageBox.information(self, "No Project", "Create or open a project before saving training settings.")
            return False
        config = deepcopy(project.training)
        previous_preprocessing_hash = preprocessing_hash(project.preprocessing)
        config.model_name = str(self.config_page.model_combo.currentData())
        config.device = DeviceMode(str(self.config_page.device_combo.currentData()))
        config.batch_size = self.config_page.batch_size_spin.value()
        config.max_epochs = self.config_page.max_epochs_spin.value()
        config.validation_every_n_epochs = self.config_page.validation_every_n_epochs_spin.value()
        config.gradient_clip_val = self.config_page.gradient_clip_spin.value()
        config.accumulate_grad_batches = self.config_page.accumulate_grad_batches_spin.value()
        config.random_seed = self.config_page.seed_spin.value()
        config.split_seed = self.config_page.split_seed_spin.value()
        target_training_steps = self.config_page.target_training_steps_spin.value()
        config.target_training_steps = target_training_steps or None
        config.dinomaly_encoder_id = (
            str(self.config_page.dinomaly_encoder_combo.currentData() or "") if config.is_dinomaly else ""
        )
        if config.is_super_add:
            config.superadd_backbone_id = str(self.config_page.superadd_backbone_combo.currentData() or "")
            config.superadd_precision = str(self.config_page.superadd_precision_combo.currentData() or "")
        config.num_workers = self.config_page.workers_spin.value()
        config.threshold_method = ThresholdMethod(str(self.config_page.threshold_method_combo.currentData()))
        config.target_normal_false_reject_rate = self.config_page.threshold_false_reject_rate()
        config.minimum_required_ng_recall = (
            self.config_page.minimum_ng_recall_spin.value() / 100
            if self.config_page.minimum_ng_recall_check.isChecked()
            else None
        )
        config.pixel_threshold_enabled = self.config_page.pixel_threshold_check.isChecked()
        config.pixel_threshold = self.config_page.pixel_threshold_spin.value()
        config.maximum_final_test_false_reject_rate = self.config_page.maximum_final_test_false_reject_spin.value() / 100
        config.minimum_final_test_ok_images = self.config_page.minimum_final_test_ok_images_spin.value()
        config.minimum_final_test_ng_images = self.config_page.minimum_final_test_ng_images_spin.value()
        preprocessing = project.preprocessing
        updated_preprocessing = self._preprocessing_from_page(preprocessing)
        config.apply_model_defaults(self._training_image_count())
        try:
            config.validate()
            updated_preprocessing.validate()
            rectified_size = self._effective_preprocessing_size()
            if rectified_size is not None:
                updated_preprocessing.resolve(config.model_name, rectified_size)
        except ValueError as exc:
            if show_errors:
                QMessageBox.warning(self, "Invalid Training Settings", str(exc))
            return False
        changed = config != project.training or preprocessing_hash(updated_preprocessing) != previous_preprocessing_hash
        candidate = deepcopy(project)
        candidate.training = config
        candidate.preprocessing = updated_preprocessing
        if changed:
            candidate.last_training_status = "Retraining required"
        try:
            self.project_manager.save_project(candidate)
        except OSError as exc:
            if show_errors:
                QMessageBox.warning(self, "Could Not Save Project", str(exc))
            return False
        project.training = candidate.training
        project.preprocessing = candidate.preprocessing
        project.last_training_status = candidate.last_training_status
        if changed:
            self._mark_retraining_required()
        self._refresh_config_page()
        if show_dialog:
            QMessageBox.information(self, "Configuration Saved", "Training settings were saved to the project.")
        return True

    def _refresh_config_page(self) -> None:
        config = self.current_project.training if self.current_project else TrainingConfig()
        preprocessing = self.current_project.preprocessing if self.current_project else PreprocessingConfig()
        try:
            definition = self.model_registry.get(config.model_name)
        except ValueError:
            definition = self.model_registry.get("patchcore")
        model_index = self.config_page.model_combo.findData(definition.key)
        self.config_page.model_combo.setCurrentIndex(max(model_index, 0))
        device_index = self.config_page.device_combo.findData(config.device.value)
        self.config_page.device_combo.setCurrentIndex(max(device_index, 0))
        self.config_page.batch_size_spin.setValue(config.batch_size)
        self.config_page.max_epochs_spin.setValue(config.max_epochs)
        self.config_page.validation_every_n_epochs_spin.setValue(config.validation_every_n_epochs)
        self.config_page.gradient_clip_spin.setValue(config.gradient_clip_val)
        self.config_page.accumulate_grad_batches_spin.setValue(config.accumulate_grad_batches)
        self.config_page.seed_spin.setValue(config.random_seed)
        self.config_page.split_seed_spin.setValue(config.split_seed)
        self.config_page.workers_spin.setValue(config.num_workers)
        self.config_page.target_training_steps_spin.setValue(config.target_training_steps or 0)
        self.config_page.set_dinomaly_encoder(config.dinomaly_encoder_name)
        self.config_page.set_superadd_settings(config.superadd_backbone_id, config.superadd_precision)
        threshold_method_index = self.config_page.threshold_method_combo.findData(config.threshold_method.value)
        self.config_page.threshold_method_combo.setCurrentIndex(max(threshold_method_index, 0))
        target_rate_index = self.config_page.threshold_fpr_combo.findData(config.target_normal_false_reject_rate)
        self.config_page.threshold_fpr_combo.setCurrentIndex(target_rate_index if target_rate_index >= 0 else 3)
        self.config_page.threshold_fpr_spin.setValue(config.target_normal_false_reject_rate * 100)
        self.config_page.minimum_ng_recall_check.setChecked(config.minimum_required_ng_recall is not None)
        if config.minimum_required_ng_recall is not None:
            self.config_page.minimum_ng_recall_spin.setValue(config.minimum_required_ng_recall * 100)
        self.config_page.pixel_threshold_check.setChecked(config.pixel_threshold_enabled)
        self.config_page.pixel_threshold_spin.setValue(config.pixel_threshold)
        self.config_page.maximum_final_test_false_reject_spin.setValue(config.maximum_final_test_false_reject_rate * 100)
        self.config_page.minimum_final_test_ok_images_spin.setValue(config.minimum_final_test_ok_images)
        self.config_page.minimum_final_test_ng_images_spin.setValue(config.minimum_final_test_ng_images)
        self.config_page.tiling_check.setChecked(preprocessing.tiling.enabled)
        aggregation_index = self.config_page.score_aggregation_combo.findData(preprocessing.score_aggregation.value)
        self.config_page.score_aggregation_combo.setCurrentIndex(max(aggregation_index, 0))
        self.config_page.top_k_fraction_spin.setValue(preprocessing.top_k_fraction * 100)
        self.config_page._update_threshold_controls()
        self.config_page._update_preprocessing_controls()
        self.config_page._update_model_support()
        if preprocessing.preprocessing_contract_version == LEGACY_PREPROCESSING_CONTRACT_VERSION:
            self.config_page.set_padding_policy(PaddingPolicy.AUTOMATIC, 0, 0, editable=False)
        else:
            self.config_page.set_padding_policy(
                preprocessing.padding_policy,
                preprocessing.custom_padding_right,
                preprocessing.custom_padding_bottom,
                editable=True,
            )
        self._refresh_preprocessing_geometry()
        self.training_page.active_model_label.setText(definition.display_name)
        self.training_page.active_device_label.setText(self.DEVICE_TITLES.get(config.device.value, config.device.value))
        self._update_model_action()
        self._update_estimated_training_steps()

    def _training_image_count(self) -> int:
        """Return the deterministic training subset size when project data is available."""
        project = self.current_project
        if project is None:
            return 1
        return self._validated_training_count or max(project.dataset.folders[DatasetRole.OK_TRAIN].image_count, 1)

    def _update_estimated_training_steps(self) -> None:
        """Keep the UI estimate aligned with the selected model and saved default policy."""
        model_key = str(self.config_page.model_combo.currentData())
        config = TrainingConfig(
            model_name=model_key,
            batch_size=self.config_page.batch_size_spin.value(),
            max_epochs=self.config_page.max_epochs_spin.value(),
            target_training_steps=self.config_page.target_training_steps_spin.value() or None,
        )
        config.apply_model_defaults(self._training_image_count())
        self.config_page.set_estimated_training_steps(
            config.estimated_training_steps(self._training_image_count()),
            config.max_epochs,
        )

    def _sync_split_seed_on_initial_edit(self) -> None:
        """Keep new projects deterministic until a user deliberately changes the split seed."""
        if self.config_page.split_seed_spin.value() == 42:
            self.config_page.split_seed_spin.setValue(self.config_page.seed_spin.value())

    def _update_model_action(self) -> None:
        try:
            definition = self.model_registry.get(str(self.config_page.model_combo.currentData()))
        except ValueError:
            return
        self.training_page.active_model_label.setText(definition.display_name)
        self.ui_translator.set_button_text(
            self.training_page.start_button,
            "Run Evaluation" if definition.execution_mode is ModelExecutionMode.EVALUATE else "Start Training",
        )

    def _reset_training_config(self) -> None:
        if self.current_project is None:
            return
        previous_training = deepcopy(self.current_project.training)
        previous_preprocessing_hash = preprocessing_hash(self.current_project.preprocessing)
        self.current_project.training = TrainingConfig()
        self.current_project.preprocessing = PreprocessingConfig()
        if self.current_project.training != previous_training or preprocessing_hash(self.current_project.preprocessing) != previous_preprocessing_hash:
            self._mark_retraining_required()
        self._refresh_config_page()

    def _preprocessing_from_page(self, existing: PreprocessingConfig) -> PreprocessingConfig:
        """Read v3 operator settings while retaining legacy policy semantics byte-for-byte."""
        if existing.preprocessing_contract_version == LEGACY_PREPROCESSING_CONTRACT_VERSION:
            return existing
        return PreprocessingConfig(
            preprocessing_contract_version=existing.preprocessing_contract_version,
            padding_mode=existing.padding_mode,
            padding_policy=self.config_page.padding_policy(),
            padding_value_rgb=existing.padding_value_rgb,
            custom_padding_right=self.config_page.custom_right_padding_spin.value(),
            custom_padding_bottom=self.config_page.custom_bottom_padding_spin.value(),
            tiling=TilingConfig(
                enabled=self.config_page.tiling_check.isChecked(),
                tile_width=existing.tiling.tile_width,
                tile_height=existing.tiling.tile_height,
                overlap_x=existing.tiling.overlap_x,
                final_tile_alignment=existing.tiling.final_tile_alignment,
            ),
            score_aggregation=ScoreAggregation(str(self.config_page.score_aggregation_combo.currentData())),
            top_k_fraction=self.config_page.top_k_fraction_spin.value() / 100,
            aspect_ratio_tolerance=existing.aspect_ratio_tolerance,
            image_preprocessing=existing.image_preprocessing,
        )

    def _effective_preprocessing_size(self) -> tuple[int, int] | None:
        """Return the current ROI size, or the single validated source resolution with no ROI."""
        project = self.current_project
        if project is None:
            return None
        if project.inspection_region.enabled:
            return project.inspection_region.rectified_size() if project.inspection_region.is_configured else None
        sizes: set[tuple[int, int]] = set()
        for role, folder in project.dataset.folders.items():
            if role is DatasetRole.MASKS:
                continue
            directory = folder.resolved_path()
            if directory is None or not directory.is_dir():
                continue
            for source_path in directory.rglob("*"):
                if not source_path.is_file() or source_path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                    continue
                try:
                    from PIL import Image

                    with Image.open(source_path) as image:
                        sizes.add(image.size)
                except OSError:
                    continue
        return next(iter(sizes)) if len(sizes) == 1 else None

    def _refresh_preprocessing_geometry(self, *_args: object) -> None:
        """Show only geometry that the active preprocessing policy can actually resolve."""
        project = self.current_project
        if project is None:
            self.config_page.set_preprocessing_geometry(
                rectified_size=None,
                automatic_padding=None,
                prepared_size=None,
                alignment=None,
                allow_nearest_size=False,
            )
            return
        rectified_size = self._effective_preprocessing_size()
        preprocessing = project.preprocessing
        if preprocessing.preprocessing_contract_version == LEGACY_PREPROCESSING_CONTRACT_VERSION:
            self.config_page.set_preprocessing_geometry(
                rectified_size=rectified_size,
                automatic_padding=None,
                prepared_size=None,
                alignment=None,
                validation_message="Legacy preprocessing-v2 remains unchanged. Reset configuration to opt into dynamic padding.",
                allow_nearest_size=False,
            )
            return
        if rectified_size is None:
            self.config_page.set_preprocessing_geometry(
                rectified_size=None,
                automatic_padding=None,
                prepared_size=None,
                alignment=None,
                validation_message="Select a complete ROI or dataset images with one shared resolution.",
                allow_nearest_size=False,
            )
            return
        model_id = str(self.config_page.model_combo.currentData())
        page_policy = self._preprocessing_from_page(preprocessing)
        automatic_policy = replace(page_policy, padding_policy=PaddingPolicy.AUTOMATIC)
        try:
            automatic_plan = automatic_policy.resolve(model_id, rectified_size)
            plan = page_policy.resolve(model_id, rectified_size)
        except ValueError as exc:
            try:
                automatic_plan = automatic_policy.resolve(model_id, rectified_size)
                automatic_padding = automatic_plan.resolved_padding[2:]
                alignment = automatic_plan.model_alignment
            except ValueError:
                automatic_padding = None
                alignment = None
            self.config_page.set_preprocessing_geometry(
                rectified_size=rectified_size,
                automatic_padding=automatic_padding,
                prepared_size=None,
                alignment=alignment,
                validation_message=str(exc),
            )
            return
        self.config_page.set_preprocessing_geometry(
            rectified_size=rectified_size,
            automatic_padding=automatic_plan.resolved_padding[2:],
            prepared_size=plan.model_input_size,
            alignment=plan.model_alignment,
            validation_message="",
        )

    def _mark_retraining_required(self) -> None:
        """Clear current-only views after a project policy affecting model inputs changes."""
        if self.current_project is None:
            return
        self.current_project.last_training_status = "Retraining required"
        self._refresh_project_summary()
        self.results_page.clear_results()
        self._inference_run_directory = None
        self.inference_page.set_training_run(Path("-"), "-")
        self.inference_page.set_status("Retraining required")

    def _start_training(self) -> None:
        project = self.current_project
        if project is None:
            QMessageBox.information(self, "No Project", "Create or open a project before starting training.")
            return
        if not self._save_training_config(show_dialog=False, show_errors=True):
            self._training_not_started()
            return
        candidate = deepcopy(project)
        def prepare(cancelled, progress):
            report = DatasetValidator(cancelled, progress).validate(candidate.dataset, candidate.inspection_region)
            if not report.is_valid:
                raise ValueError(
                    "Resolve dataset validation errors before training: "
                    + "; ".join(
                        f"{issue.message} ({Path(issue.path).name})" if issue.path else issue.message
                        for issue in report.errors[:3]
                    )
                )
            snapshot = freeze_run(candidate, self.project_manager, cancelled, progress)
            import json
            payload = json.loads(snapshot.read_text(encoding="utf-8"))
            counts = {role: len(paths) for role, paths in payload["effective_split"].items()}
            summary = (f"Model: {candidate.training.model_name} | Device selection: {candidate.training.device.value} | "
                       f"Split seed: {candidate.training.split_seed}\n"
                       + " | ".join(f"{role}: {count}" for role, count in counts.items())
                       + f"\nPreflight: dataset validated; configuration and split frozen. {len(report.warnings)} warning(s).")
            return snapshot, summary, report
        def launch(prepared):
            if self.current_project is project:
                snapshot, summary, report = prepared
                # Keep image counts and previews truthful for the data that was just frozen.
                self._update_dataset_metadata(report)
                self._save_project(show_dialog=False)
                self._refresh_dataset_page()
                self._launch_training(snapshot, summary)
            else:
                self._training_not_started()
        self._run_background("Preparing training snapshot", prepare, launch, on_failure=self._training_not_started)

    def _launch_training(self, snapshot, summary=""):
        project = self.current_project
        if project is None:
            return
        self.training_page.frozen_run_summary.setText(summary)
        self._run_metrics.clear()
        self.training_page.log_output.clear()
        self.ui_translator.set_label_text(self.training_page.current_stage_label, "Starting training")
        self.training_page.stage_progress.setRange(0, 0)
        self.training_page.dataset_counts_label.setText(
            f"OK: {project.dataset.folders[DatasetRole.OK_TRAIN].image_count}, "
            f"NG: {project.dataset.folders[DatasetRole.NG_TEST].image_count}"
        )
        # A new model is about to be trained: a test with the previous one ends here, so that two
        # models never share the GPU.
        self.viewer_test_controller.cancel()
        self.speed_test_controller.cancel()
        self.camera_page.stop_check()
        try:
            self.training_controller.start(snapshot)
        except RuntimeError as exc:
            QMessageBox.warning(self, "Could Not Start Training", str(exc))
            self._training_not_started()

    def _open_project_logs(self) -> None:
        if self.current_project is None:
            return
        logs_path = self.current_project.root_path / "logs"
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(logs_path.resolve())))

    def _update_training_progress(self, current: int, total: int) -> None:
        self.training_page.overall_progress.setRange(0, max(total, 1))
        self.training_page.overall_progress.setValue(current)

    def _update_training_stage(self, stage: str) -> None:
        self.ui_translator.set_label_text(self.training_page.current_stage_label, stage)
        self._append_training_log("stage", f"{self.training_page.elapsed_time_label.text()} {stage}")
        self.training_page.stage_progress.setRange(0, 0)

    def _update_training_stage_progress(self, current: int, total: int) -> None:
        self.training_page.stage_progress.setRange(0, max(total, 0))
        self.training_page.stage_progress.setValue(min(current, max(total, 1)))

    def _append_training_log(self, level: str, message: str) -> None:
        self.training_page.append_log(level, message)
        # The worker reports the processor it actually resolved ("Using gpu device").
        if message.startswith("Using ") and message.endswith(" device"):
            resolved = message[len("Using ") : -len(" device")].strip().lower()
            if resolved in self.DEVICE_TITLES:
                self.training_page.active_device_label.setText(self.DEVICE_TITLES[resolved])

    def _record_metric(self, name: str, value: object) -> None:
        self._run_metrics[name] = str(value)
        self.results_page.set_metrics(self._run_metrics)

    def _update_elapsed_time(self):
        if self._training_clock.isValid():
            seconds = self._training_clock.elapsed() // 1000
            self.training_page.elapsed_time_label.setText(f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}")

    def _set_training_running(self, running: bool) -> None:
        if running:
            self._training_clock.start()
            self._update_elapsed_time()
            self._elapsed_timer.start()
        else:
            self._update_elapsed_time()
            self._elapsed_timer.stop()
        self.training_page.start_button.setEnabled(not running)
        self.training_page.cancel_button.setEnabled(running)
        self.home_page.set_training_running(running)
        self.compare_page.set_busy(running)
        for page in (self.home_page, self.dataset_page, self.config_page, self.inspection_region_page, self.preprocess_images_page):
            page.setEnabled(not running)

    def _training_completed(self, result_dir: str) -> None:
        run_path = Path(result_dir)
        try:
            completed_run = self.result_parser.read_completed_training_run(run_path)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self.results_page.clear_results()
            self._training_failed("Training results are incomplete or invalid", str(exc))
            return
        self.results_page.set_training_run(completed_run)
        if self.current_project is not None:
            self.current_project.last_training_status = "Completed"
            # A newly trained model becomes the displayed one again.
            self.current_project.selected_run = ""
            self._save_project(show_dialog=False)
            self._refresh_project_views()
        self.ui_translator.set_label_text(self.training_page.current_stage_label, "Completed")
        self.training_page.stage_progress.setRange(0, 1)
        self.training_page.stage_progress.setValue(1)
        self._append_training_log("info", f"Results saved to {result_dir}")
        self._set_inference_run(run_path, show_error=False)
        if self._comparison_active:
            # Started from the event loop so this run's signals are fully delivered first.
            QTimer.singleShot(0, self._train_next_comparison_model)
        else:
            self._show_page("Results")

    def _load_latest_results(self, project: ProjectConfig | None) -> None:
        """Restore the most recent completed run when a project is opened."""
        if project is None:
            self.results_page.clear_results()
            return
        expected_roi_hash = inspection_region_hash(project.inspection_region)
        summaries = sorted(
            (project.root_path / "runs").glob("*/results.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if not summaries:
            self.results_page.clear_results()
            return
        if project.selected_run:
            # The run the operator chose on the Compare Models page is shown before newer ones.
            chosen = project.root_path / "runs" / project.selected_run / "results.json"
            summaries = [chosen] + [path for path in summaries if path != chosen] if chosen.is_file() else summaries
        for summary_path in summaries:
            try:
                run = self.result_parser.read_training_run(summary_path)
                if run.inspection_region_hash == expected_roi_hash and self._run_uses_project_preprocessing(
                    summary_path.parent, run, project
                ):
                    self.results_page.set_training_run(run)
                    self._display_active_threshold_revision(summary_path.parent)
                    return
            except (OSError, ValueError, TypeError):
                continue
        self.results_page.clear_results()

    @staticmethod
    def _run_uses_project_preprocessing(run_directory: Path, run: TrainingRun, project: ProjectConfig) -> bool:
        """Return whether ``run`` was trained with the project's current preprocessing policy.

        A run summary records the hash of its resolved, model-ready plan, which is never equal to
        the hash of the project policy it was resolved from. The run manifest stores that policy
        hash for this comparison; summaries without one are compared the historical way.
        """
        expected = preprocessing_hash(project.preprocessing)
        try:
            contract = read_run_manifest(run_directory).get("preprocessing_contract", {})
        except (OSError, ValueError, TypeError):
            contract = {}
        recorded = contract.get("project_policy_sha256") if isinstance(contract, dict) else None
        if isinstance(recorded, str) and recorded:
            return recorded == expected
        return run.preprocessing_hash == expected

    def _training_cancelled(self) -> None:
        if self.current_project is not None:
            self.current_project.last_training_status = "Cancelled"
            self._save_project(show_dialog=False)
            self._refresh_project_summary()
        self.training_page.current_stage_label.setText("Cancelled")
        self.training_page.stage_progress.setRange(0, 1)
        self.training_page.stage_progress.setValue(0)
        self._append_training_log("info", "Training cancelled; partial artifacts retained for diagnosis.")
        if self._comparison_active:
            self._finish_model_comparison(stopped=True)

    def _training_failed(self, message: str, details: str) -> None:
        if self.current_project is not None:
            self.current_project.last_training_status = "Failed"
            self._save_project(show_dialog=False)
            self._refresh_project_views()
        self.training_page.current_stage_label.setText("Failed")
        self._append_training_log("error", details or message)
        self.training_page.stage_progress.setRange(0, 1)
        self.training_page.stage_progress.setValue(0)
        if self._comparison_active:
            # One model that cannot be trained must not stop the others; it is named in the summary.
            self._comparison_failures.append(self._model_title(self.current_project.training.model_name)
                                             if self.current_project is not None else message)
            QTimer.singleShot(0, self._train_next_comparison_model)
            return
        QMessageBox.warning(self, self.ui_translator.text("Training Failed"), self.ui_translator.text(message))

    def _load_default_inference_run(self, project: ProjectConfig | None) -> None:
        """Select the newest saved training run when opening a project."""
        if project is None:
            self._inference_run_directory = None
            self.inference_page.set_training_run(Path("-"), "-")
            return
        if self._inference_run_directory is None or not self._inference_run_directory.is_relative_to(project.root_path):
            run_configs = sorted(
                (project.root_path / "runs").glob("*/config.json"),
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            )
            if project.selected_run:
                chosen = project.root_path / "runs" / project.selected_run / "config.json"
                if chosen.is_file():
                    run_configs = [chosen] + [path for path in run_configs if path != chosen]
            for config_path in run_configs:
                if self._set_inference_run(config_path.parent, show_error=False):
                    return
            self._inference_run_directory = None
            self.inference_page.set_training_run(Path("-"), "-")

    def _choose_inference_run(self) -> None:
        initial_directory = (
            self.current_project.root_path / "runs" if self.current_project else self._default_dialog_directory()
        )
        selected = QFileDialog.getExistingDirectory(self, "Select Completed Training Run", str(initial_directory))
        if selected:
            self._set_inference_run(Path(selected), show_error=True)

    def _set_inference_run(self, run_directory: Path, show_error: bool) -> bool:
        run_directory = run_directory.expanduser().resolve()
        config_path = run_directory / "config.json"
        if not config_path.is_file():
            if show_error:
                QMessageBox.warning(
                    self,
                    "Invalid Training Run",
                    "Select a training run containing config.json and run_manifest.json.",
                )
            return False
        try:
            read_canonical_checkpoint(run_directory)
            active_revision = self.threshold_revision_service.read_active_revision(run_directory)
            threshold_metadata = read_persisted_threshold_metadata(run_directory)
            decision_threshold = (
                active_revision.image_operating_point.threshold
                if active_revision is not None
                else read_persisted_threshold(run_directory)
            )
            run_inspection_region = read_verified_inspection_region(run_directory)
            run_preprocessing_plan = read_verified_preprocessing_plan(run_directory)
            if self.current_project is not None and inspection_region_hash(run_inspection_region) != inspection_region_hash(
                self.current_project.inspection_region
            ):
                raise ValueError("The run inspection ROI does not match the current project. Train a new compatible run.")
            config = TrainingConfig.from_dict(__import__("json").loads(config_path.read_text(encoding="utf-8")))
            model_name = self.model_registry.get(config.model_name).display_name
            preprocessing_status = "Ready"
            if run_preprocessing_plan is None:
                preprocessing_status = "Historical legacy preprocessing"
            elif self.current_project is not None:
                preprocessing_contract = read_run_manifest(run_directory).get("preprocessing_contract", {})
                if preprocessing_contract.get("project_policy_sha256") != preprocessing_hash(self.current_project.preprocessing):
                    preprocessing_status = "Historical preprocessing policy"
            profile = run_preprocessing_plan.image_preprocessing if run_preprocessing_plan is not None else None
            profile_summary = "legacy_none_v1"
            if profile is not None:
                operations = profile.to_dict()["operations"]
                operation_names = [str(operation.get("type", "")) for operation in operations if isinstance(operation, dict)]
                profile_summary = f"{profile.profile_id}: {', '.join(operation_names) if operation_names else 'no additional operations'}"
                manifest_contract = read_run_manifest(run_directory).get("preprocessing_contract", {})
                plan_hash = manifest_contract.get("metadata_sha256") if isinstance(manifest_contract, dict) else None
                valid_area = run_preprocessing_plan.rectified_size[0] * run_preprocessing_plan.rectified_size[1]
                canvas_area = run_preprocessing_plan.model_input_size[0] * run_preprocessing_plan.model_input_size[1]
                padding_percent = (canvas_area - valid_area) * 100 / valid_area if valid_area else 0
                profile_summary = f"{profile_summary} | plan {str(plan_hash)[:12]} | padding {padding_percent:.1f}%"
        except (OSError, ValueError, TypeError):
            if show_error:
                QMessageBox.warning(
                    self,
                    "Invalid Training Run",
                    "Select a completed run with a manifest-verified canonical checkpoint and valid configuration.",
                )
            return False
        self._inference_run_directory = run_directory
        self.inference_page.set_training_run(
            run_directory,
            model_name,
            decision_threshold,
            calibrated_threshold=float(threshold_metadata.get("threshold_raw", decision_threshold)),
            threshold_source=(
                f"active decision revision: {active_revision.revision_path.stem}"
                if active_revision is not None
                else "calibrated run manifest"
            ),
            score_semantic=(
                active_revision.image_operating_point.score_semantic
                if active_revision is not None
                else str(threshold_metadata.get("score_semantic", ""))
            ),
            preprocessing_summary=profile_summary,
        )
        self.inference_page.set_status(preprocessing_status)
        return True

    def _display_active_threshold_revision(self, run_directory: Path) -> None:
        """Restore regenerated results for the active revision without altering canonical results."""
        revision = self.threshold_revision_service.read_active_revision(run_directory)
        if revision is None:
            return
        self.results_page.display_threshold_revision(
            revision.revision_path.stem,
            revision.image_operating_point.threshold,
            revision.pixel_operating_point.active_threshold,
            self.result_parser.read_predictions_csv(revision.predictions_path),
        )

    def _choose_inference_image(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Select Image for Inference",
            str(self.current_project.root_path if self.current_project else self._default_dialog_directory()),
            "Images (*.bmp *.jpeg *.jpg *.png *.tif *.tiff *.webp)",
        )
        if selected:
            self._set_inference_input(Path(selected))

    def _choose_inference_folder(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self,
            "Select Image Folder for Inference",
            str(self.current_project.root_path if self.current_project else self._default_dialog_directory()),
        )
        if selected:
            self._set_inference_input(Path(selected))

    def _choose_benchmark_run(self) -> None:
        initial_directory = self.current_project.root_path / "runs" if self.current_project else self._default_dialog_directory()
        selected = QFileDialog.getExistingDirectory(self, "Select Completed SuperADD Training Run", str(initial_directory))
        if selected:
            self._set_benchmark_run(Path(selected), show_error=True)

    def _set_benchmark_run(self, run_directory: Path, show_error: bool) -> bool:
        """Accept a completed SuperADD run without changing ordinary inference selection."""
        candidate = run_directory.expanduser().resolve()
        try:
            read_canonical_checkpoint(candidate)
            read_verified_inspection_region(candidate)
            read_verified_preprocessing_plan(candidate)
            config_path = candidate / "config.json"
            config = TrainingConfig.from_dict(__import__("json").loads(config_path.read_text(encoding="utf-8")))
            if not config.is_super_add:
                raise ValueError("Industrial checkpoint benchmarking currently supports completed SuperADD runs only.")
        except (OSError, ValueError, TypeError) as exc:
            if show_error:
                QMessageBox.warning(self, "Invalid Benchmark Run", str(exc))
            return False
        self._benchmark_run_directory = candidate
        self.inference_page.set_benchmark_selection(self._benchmark_run_directory, self._benchmark_input_path)
        return True

    def _choose_benchmark_image(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Select Benchmark Image",
            str(self.current_project.root_path if self.current_project else self._default_dialog_directory()),
            "Images (*.bmp *.jpeg *.jpg *.png *.tif *.tiff *.webp)",
        )
        if selected:
            self._set_benchmark_input(Path(selected))

    def _choose_benchmark_folder(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self,
            "Select Benchmark Image Folder",
            str(self.current_project.root_path if self.current_project else self._default_dialog_directory()),
        )
        if selected:
            self._set_benchmark_input(Path(selected))

    def _set_benchmark_input(self, input_path: Path) -> None:
        self._benchmark_input_path = input_path.expanduser().resolve()
        self.inference_page.set_benchmark_selection(self._benchmark_run_directory, self._benchmark_input_path)

    def _start_benchmark(self) -> None:
        if self._benchmark_run_directory is None or self._benchmark_input_path is None:
            QMessageBox.information(self, "Benchmark Input Required", "Select a completed SuperADD training run and benchmark image or folder.")
            return
        if self.speed_test_controller.is_busy():
            self._tell_speed_test_is_running()
            return
        try:
            self.benchmark_controller.start(
                self._benchmark_run_directory,
                self._benchmark_input_path,
                device=str(self.inference_page.benchmark_device_combo.currentData()),
                mode=str(self.inference_page.benchmark_mode_combo.currentData()),
                warmup_frames=self.inference_page.benchmark_warmup_spin.value(),
                measured_frames=self.inference_page.benchmark_iterations_spin.value(),
                target_fps=self.inference_page.benchmark_target_fps_spin.value(),
                reserve_percent=self.inference_page.benchmark_safety_reserve_spin.value(),
            )
        except (OSError, RuntimeError, ValueError) as exc:
            QMessageBox.warning(self, "Benchmark Could Not Start", str(exc))

    def _benchmark_completed(self, json_path: str, csv_path: str) -> None:
        try:
            payload = read_benchmark_json(Path(json_path))
        except (OSError, ValueError) as exc:
            self._benchmark_failed(str(exc))
            return
        self._benchmark_json_path = Path(json_path)
        self._benchmark_csv_path = Path(csv_path)
        self.inference_page.display_benchmark(payload)
        self.inference_page.set_status("Industrial benchmark completed")

    def _benchmark_failed(self, message: str) -> None:
        self.inference_page.set_status("Industrial benchmark failed or cancelled")
        self._append_inference_log("error", message)

    def _export_benchmark_artifact(self, extension: str) -> None:
        source = self._benchmark_json_path if extension == "json" else self._benchmark_csv_path
        if source is None or not source.is_file():
            QMessageBox.information(self, "No Benchmark Result", "Run an industrial benchmark before exporting its result.")
            return
        selected, _ = QFileDialog.getSaveFileName(
            self,
            f"Export Benchmark {extension.upper()}",
            str(self._default_dialog_directory() / source.name),
            f"{extension.upper()} Files (*.{extension})",
        )
        if selected:
            shutil.copy2(source, Path(selected))

    def _set_inference_input(self, input_path: Path) -> None:
        self._inference_input_path = input_path.resolve()
        self.inference_page.set_input_path(self._inference_input_path)
        self.inference_page.set_status("Ready")

    def _save_inference_decision_revision(self, proposed_threshold: float, operator_note: str) -> None:
        """Confirm and atomically activate a decision-only revision for the run loaded on the Inference page."""
        run_directory = self._inference_run_directory
        if run_directory is None:
            QMessageBox.information(self, "No Training Run", "Load a completed training run before changing decisions.")
            return
        try:
            self.inference_page.validate_decision_preview_semantics()
            active_revision = self.threshold_revision_service.read_active_revision(run_directory)
            threshold_metadata = read_persisted_threshold_metadata(run_directory)
            active_threshold = (
                active_revision.image_operating_point.threshold
                if active_revision is not None
                else read_persisted_threshold(run_directory)
            )
            score_semantic = (
                active_revision.image_operating_point.score_semantic
                if active_revision is not None
                else str(threshold_metadata.get("score_semantic", ""))
            )
            if not score_semantic:
                raise ValueError("The loaded run does not declare an authoritative decision score semantic.")
            if self.inference_page.active_decision_score_semantic != score_semantic:
                raise ValueError("The loaded inference score semantic no longer matches the authoritative persisted run.")
            if self.inference_page.active_deployment_threshold != active_threshold:
                raise ValueError("The loaded inference active threshold no longer matches the authoritative persisted run.")
            preview = self.threshold_revision_service.preview_decision_threshold(
                run_directory,
                proposed_threshold,
                score_semantic,
            )
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.warning(self, "Decision Revision Failed", str(exc))
            return
        counts = self.inference_page.decision_preview_counts()
        final_test_details = [
            f"Persisted final-test OK -> NG: {preview.ok_to_ng_changes}",
            f"Persisted final-test NG -> OK: {preview.ng_to_ok_changes}",
        ]
        if preview.false_reject_rate is not None:
            final_test_details.append(f"Persisted false-reject rate: {preview.false_reject_rate:.2%}")
        if preview.ng_recall is not None:
            final_test_details.append(f"Persisted NG recall: {preview.ng_recall:.2%}")
        if preview.outside_calibration_range:
            final_test_details.append("Warning: proposed threshold is outside observed calibration score range.")
        confirmation = "\n".join(
            [
                f"Active deployment threshold: {active_threshold:.12g}",
                f"Proposed deployment threshold: {proposed_threshold:.12g}",
                f"Current inference-list OK -> NG: {counts['ok_to_ng']}",
                f"Current inference-list NG -> OK: {counts['ng_to_ok']}",
                *final_test_details,
                "The model is not rerun. Heatmaps and pixel masks do not change.",
            ]
        )
        confirmed = QMessageBox.question(
            self,
            "Confirm Decision Revision",
            confirmation,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if confirmed != QMessageBox.StandardButton.Yes:
            return
        try:
            revision = self.threshold_revision_service.create_revision(
                run_directory,
                ImageThresholdOperatingPoint(proposed_threshold, score_semantic),
                operator_note=operator_note,
            )
            revised_predictions = self.result_parser.read_predictions_csv(revision.predictions_path)
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.warning(self, "Decision Revision Failed", str(exc))
            return
        self.inference_page.set_active_decision_threshold(
            revision.image_operating_point.threshold,
            f"active decision revision: {revision.revision_path.stem}",
            revision.image_operating_point.score_semantic,
        )
        result_run_directory = self.results_page.current_run_directory
        if result_run_directory is not None and result_run_directory.resolve() == run_directory.resolve():
            self.results_page.display_threshold_revision(
                revision.revision_path.stem,
                revision.image_operating_point.threshold,
                revision.pixel_operating_point.active_threshold,
                revised_predictions,
            )

    def _start_inference(self) -> None:
        if self._inference_run_directory is None:
            QMessageBox.information(self, "No Training Run", "Load a completed training run first.")
            return
        if self._inference_input_path is None:
            QMessageBox.information(self, "No Inference Input", "Select an image or image folder first.")
            return
        if self.speed_test_controller.is_busy():
            self._tell_speed_test_is_running()
            return
        self.inference_page.clear_predictions()
        self.inference_page.clear_log()
        self.inference_page.set_progress(0, 1)
        self.inference_page.set_status("Running inference")
        try:
            self.inference_controller.start(
                self._inference_run_directory,
                self._inference_input_path,
            )
        except RuntimeError as exc:
            QMessageBox.warning(self, "Could Not Start Inference", str(exc))

    def _append_inference_log(self, level: str, message: str) -> None:
        self.inference_page.append_log(level, message)
        if level == "error":
            self.inference_page.set_status("Inference failed")
        elif message:
            self.inference_page.set_status(message.splitlines()[0])

    def _record_inference_prediction(self, prediction: PredictionResult) -> None:
        self.inference_page.append_prediction(prediction)

    def _inference_completed(self, output_directory: str) -> None:
        self.inference_page.set_status(f"Completed: {Path(output_directory).name}")
        self.inference_page.set_progress(len(self.inference_page.predictions), len(self.inference_page.predictions))
        self.inference_page.append_log("info", f"Results saved to {output_directory}")

    def _inference_failed(self, message: str, details: str) -> None:
        self.inference_page.set_status("Inference failed")
        self.inference_page.append_log("error", details or message)
        QMessageBox.warning(self, "Inference Failed", message)

    def _export_inference_csv(self) -> None:
        if not self.inference_page.predictions:
            QMessageBox.information(self, "No Inference Results", "Run inference before exporting predictions.")
            return
        initial_directory = (
            self.current_project.root_path / "exports" if self.current_project else self._default_dialog_directory()
        )
        selected, _ = QFileDialog.getSaveFileName(
            self,
            "Export Inference Results",
            str(initial_directory / "inference_predictions.csv"),
            "CSV files (*.csv)",
        )
        if not selected:
            return
        try:
            path = self.result_parser.export_predictions_csv(Path(selected), self.inference_page.predictions)
        except OSError as exc:
            QMessageBox.warning(self, "Could Not Export Results", str(exc))
            return
        self.inference_page.set_status(f"Exported {path.name}")

    def _export_inference_ng_images(self) -> None:
        predictions = self.inference_page.ng_predictions_for_export()
        if not predictions:
            QMessageBox.information(
                self,
                "No NG Detections",
                "No selected results meet the current NG export threshold.",
            )
            return
        initial_directory = (
            self.current_project.root_path / "exports" if self.current_project else self._default_dialog_directory()
        )
        selected = QFileDialog.getExistingDirectory(self, "Export Raw NG Images", str(initial_directory))
        if not selected:
            return
        try:
            copied_paths = self._copy_raw_ng_images(predictions, Path(selected))
        except OSError as exc:
            QMessageBox.warning(self, "Could Not Export NG Images", str(exc))
            return
        self.inference_page.set_status(f"Exported {len(copied_paths)} raw NG image(s)")

    @staticmethod
    def _copy_raw_ng_images(predictions: list[PredictionResult], destination: Path) -> list[Path]:
        """Copy source-image bytes for post-inference NG review."""
        sources = [Path(prediction.source_path).expanduser() for prediction in predictions]
        missing = next((source for source in sources if not source.is_file()), None)
        if missing is not None:
            raise FileNotFoundError(f"Raw NG source image is unavailable: {missing}")
        destination.mkdir(parents=True, exist_ok=True)
        copied_paths: list[Path] = []
        for index, source in enumerate(sources, start=1):
            candidate = destination / f"NG_{index:04d}_{source.name}"
            duplicate_index = 1
            while candidate.exists():
                candidate = destination / f"NG_{index:04d}_{source.stem}_{duplicate_index}{source.suffix}"
                duplicate_index += 1
            shutil.copy2(source, candidate)
            copied_paths.append(candidate)
        return copied_paths

