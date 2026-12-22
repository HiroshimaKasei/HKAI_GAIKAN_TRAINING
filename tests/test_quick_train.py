"""Quick Train workflow, Simple/Advanced mode, theme and saved display preferences."""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PIL import Image
from PySide6.QtCore import QCoreApplication, QDeadlineTimer
from PySide6.QtWidgets import QApplication

from app.core.dataset_manager import count_supported_images
from app.core.dataset_validator import DatasetValidator
from app.core.model_registry import ModelRegistry
from app.core.project_manager import ProjectManager
from app.core.settings_manager import SettingsManager, UiPreferences
from app.core.superadd_backbone_registry import SuperAddBackboneRegistry
from app.core.training_presets import (
    DEFAULT_PRESET_KEY,
    PRESETS,
    apply_preset,
    get_preset,
    matching_preset,
)
from app.models.dataset_config import DatasetConfig, DatasetRole, FolderImportMode
from app.models.training_config import TrainingConfig
from app.models.training_run import TrainingRun
from app.ui import main_window as main_window_module
from app.ui.main_window import MainWindow
from app.ui.pages.home_page import CUSTOM_PRESET_KEY
from app.ui.styles import APP_STYLE, DARK_THEME, LIGHT_THEME, build_style, theme_colors


def _write_images(folder: Path, count: int, color: tuple[int, int, int] = (40, 160, 90)) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        Image.new("RGB", (32, 32), color=(color[0], color[1], (color[2] + index * 7) % 256)).save(
            folder / f"image_{index:03d}.png"
        )
    return folder


@pytest.fixture()
def application():
    app = QApplication.instance() or QApplication([])
    previous_style = app.styleSheet()
    previous_palette = app.palette()
    yield app
    # Re-applying a style sheet re-polishes every widget in the process, including windows other
    # test modules left behind, so restore it only when a test actually switched the theme.
    if app.styleSheet() != previous_style:
        app.setStyleSheet(previous_style)
    if app.palette() != previous_palette:
        app.setPalette(previous_palette)
    if app.property("ui_theme") is not None:
        app.setProperty("ui_theme", None)


@pytest.fixture()
def window(application, tmp_path: Path):
    main_window = MainWindow(SettingsManager(), ProjectManager(tmp_path / "projects"))
    yield main_window
    main_window.close()
    main_window.deleteLater()
    application.processEvents()


def _wait_for_background(window: MainWindow) -> None:
    deadline = QDeadlineTimer(20_000)
    while window._background_task is not None and not deadline.hasExpired():
        QCoreApplication.processEvents()
    assert window._background_task is None, "background task did not finish"
    QCoreApplication.processEvents()


# ---------------------------------------------------------------- preferences


def test_ui_preferences_round_trip_and_survive_a_damaged_file(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    settings = SettingsManager()

    assert settings.load_ui_preferences() == UiPreferences(language="en", theme="dark", advanced_mode=False)

    chosen = UiPreferences(language="ja", theme="light", advanced_mode=True)
    settings.save_ui_preferences(chosen)
    assert settings.load_ui_preferences() == chosen

    settings.ui_preferences_path().write_text("{not json", encoding="utf-8")
    assert settings.load_ui_preferences() == UiPreferences()

    settings.ui_preferences_path().write_text(
        '{"language": "fr", "theme": "neon", "advanced_mode": "yes"}', encoding="utf-8"
    )
    assert settings.load_ui_preferences() == UiPreferences()


def test_window_does_not_read_saved_preferences_unless_they_are_passed_in(application, tmp_path: Path) -> None:
    default_window = MainWindow(SettingsManager(), ProjectManager(tmp_path))
    assert default_window.ui_preferences() == UiPreferences()
    default_window.close()

    restored = MainWindow(
        SettingsManager(),
        ProjectManager(tmp_path),
        ui_preferences=UiPreferences(language="ja", theme="light", advanced_mode=True),
    )
    assert restored.ui_preferences() == UiPreferences(language="ja", theme="light", advanced_mode=True)
    assert restored.navigation.item(0).text() == "ホーム / プロジェクト"
    assert restored.language_buttons["ja"].isChecked()
    assert restored.theme == LIGHT_THEME
    assert restored.theme_button.toolTip() == "ダークテーマに切り替え"
    assert restored.mode_buttons[True].isChecked()
    restored.close()


# ---------------------------------------------------------------------- theme


def test_light_theme_restyles_every_rule_of_the_dark_theme() -> None:
    dark = build_style(DARK_THEME)
    light = build_style(LIGHT_THEME)

    assert dark == APP_STYLE
    # Same selectors in the same order: only colours differ, plus the light-only button rules.
    strip = lambda sheet: re.sub(r"#[0-9a-fA-F]{6}", "#", sheet)  # noqa: E731
    assert strip(light).startswith(strip(dark))
    dark_only = {"#202020", "#292929", "#1b1b1b", "#d9dcde", "#333333"}
    assert not dark_only & set(re.findall(r"#[0-9a-fA-F]{6}", light))
    assert theme_colors(LIGHT_THEME)["window"] != theme_colors(DARK_THEME)["window"]
    assert build_style("unknown") == dark


def test_light_theme_text_is_readable_on_its_backgrounds() -> None:
    def luminance(color: str) -> float:
        channels = [int(color[index : index + 2], 16) / 255 for index in (1, 3, 5)]
        linear = [value / 12.92 if value <= 0.03928 else ((value + 0.055) / 1.055) ** 2.4 for value in channels]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    def contrast(first: str, second: str) -> float:
        lighter, darker = sorted((luminance(first), luminance(second)), reverse=True)
        return (lighter + 0.05) / (darker + 0.05)

    for theme in (DARK_THEME, LIGHT_THEME):
        colors = theme_colors(theme)
        for background in ("window", "surface", "input", "button"):
            assert contrast(colors["text"], colors[background]) >= 7, (theme, background)
            assert contrast(colors["muted_text"], colors[background]) >= 4.5, (theme, background)


def test_theme_switch_is_one_click_and_reported(application, window: MainWindow) -> None:
    reported: list[UiPreferences] = []
    window.ui_preferences_changed.connect(reported.append)

    # The switch is a symbol, not words: a sun while dark is shown, a moon while light is shown.
    assert window.theme_button.text() == ""
    assert not window.theme_button.icon().isNull()
    assert window.theme_button.toolTip() == "Switch to light theme"
    sun = window.theme_button.icon().pixmap(48, 48).toImage()

    window.theme_button.click()

    assert window.theme == LIGHT_THEME
    assert application.styleSheet() == build_style(LIGHT_THEME)
    assert application.property("ui_theme") == LIGHT_THEME
    assert reported[-1].theme == LIGHT_THEME
    assert window.theme_button.toolTip() == "Switch to dark theme"
    assert window.theme_button.accessibleName() == "Switch to dark theme"
    assert window.theme_button.icon().pixmap(48, 48).toImage() != sun

    window.theme_button.click()

    assert window.theme == DARK_THEME
    assert application.styleSheet() == APP_STYLE
    assert [preferences.theme for preferences in reported] == [LIGHT_THEME, DARK_THEME]


def test_theme_symbols_are_drawn_in_the_theme_text_colour() -> None:
    from PySide6.QtGui import QColor

    from app.ui.theme_icons import MOON, SUN, theme_symbol_pixmap

    QApplication.instance() or QApplication([])
    for theme in (DARK_THEME, LIGHT_THEME):
        ink = theme_colors(theme)["text"]
        for symbol in (SUN, MOON):
            image = theme_symbol_pixmap(symbol, ink, 96).toImage()
            opaque = [
                image.pixelColor(x, y)
                for x in range(0, 96, 2)
                for y in range(0, 96, 2)
                if image.pixelColor(x, y).alpha() == 255
            ]
            assert len(opaque) > 60, (theme, symbol)
            assert all(color.rgb() == QColor(ink).rgb() for color in opaque), (theme, symbol)
            assert image.pixelColor(0, 0).alpha() == 0


def test_language_switch_is_one_click_and_reported(application, window: MainWindow) -> None:
    reported: list[UiPreferences] = []
    window.ui_preferences_changed.connect(reported.append)

    window.language_buttons["ja"].click()

    assert window.home_page.quick_start_button.text() == "学習を開始"
    assert window.mode_buttons[False].text() == "かんたん"
    assert window.language_buttons["ja"].text() == "日本語"
    assert reported[-1].language == "ja"

    window.language_buttons["en"].click()

    assert window.home_page.quick_start_button.text() == "Start Training"
    assert [preferences.language for preferences in reported] == ["ja", "en"]


# ------------------------------------------------------------ simple/advanced


def test_simple_mode_shows_only_the_pages_needed_to_train(application, window: MainWindow) -> None:
    visible = [
        title
        for index, (title, _page) in enumerate(window.PAGE_DEFINITIONS)
        if not window.navigation.item(index).isHidden()
    ]
    assert visible == ["Home / Projects", "Camera", "Training", "Results", "Image Explorer", "Compare Models", "Inference"]
    assert window.results_page.revision_group.isHidden()
    assert not window.inference_page.section_tabs.isTabVisible(1)
    assert not window.inference_page.section_tabs.isTabVisible(2)

    window.mode_buttons[True].click()

    assert all(not window.navigation.item(index).isHidden() for index in range(window.navigation.count()))
    assert not window.results_page.revision_group.isHidden()
    assert window.inference_page.section_tabs.isTabVisible(2)

    titles = [title for title, _page in window.PAGE_DEFINITIONS]
    window.navigation.setCurrentRow(titles.index("Preprocess Images"))
    window.mode_buttons[False].click()

    # A page that Simple mode hides cannot stay selected.
    assert window.navigation.currentRow() == 0
    assert window.pages.currentIndex() == 0


def test_open_advanced_settings_reveals_the_dataset_page(application, window: MainWindow) -> None:
    window.home_page.advanced_settings_button.click()

    assert window.advanced_mode
    assert window.PAGE_DEFINITIONS[window.navigation.currentRow()][0] == "Dataset"
    assert window.mode_buttons[True].isChecked()


# -------------------------------------------------------------------- presets


def test_presets_select_registered_models_and_installed_backbones() -> None:
    registry = ModelRegistry()
    backbones = SuperAddBackboneRegistry()
    assert DEFAULT_PRESET_KEY in {preset.key for preset in PRESETS}
    for preset in PRESETS:
        definition = registry.get(preset.model_name)
        assert definition.supports_export is preset.exportable
        if preset.superadd_backbone_id:
            assert backbones.get(preset.superadd_backbone_id).identifier == preset.superadd_backbone_id
        config = apply_preset(TrainingConfig(), preset)
        config.apply_model_defaults(100)
        config.validate()
        assert matching_preset(config) is preset


def test_preset_keeps_deliberate_advanced_settings() -> None:
    custom = TrainingConfig(random_seed=7, split_seed=11, num_workers=2, target_normal_false_reject_rate=0.01)

    updated = apply_preset(custom, get_preset("standard"))

    assert updated.model_name == "super_add"
    assert (updated.random_seed, updated.split_seed, updated.num_workers) == (7, 11, 2)
    assert updated.target_normal_false_reject_rate == 0.01
    assert custom.model_name == "patchcore"
    assert matching_preset(custom) is None


# ----------------------------------------------------------------- quick train


def test_count_supported_images_matches_what_training_reads(tmp_path: Path) -> None:
    folder = _write_images(tmp_path / "good", 3)
    _write_images(folder / "lot_b", 2)
    (folder / "notes.txt").write_text("not an image", encoding="utf-8")
    (folder / "Thumbs.db").write_bytes(b"\x00")

    assert count_supported_images(folder) == 5


def test_validator_ignores_operating_system_files_in_image_folders(tmp_path: Path) -> None:
    folder = _write_images(tmp_path / "good", 6)
    (folder / "Thumbs.db").write_bytes(b"\x00")
    (folder / "desktop.ini").write_text("[.ShellClassInfo]", encoding="utf-8")
    config = DatasetConfig()
    config.folders[DatasetRole.OK_TRAIN].path = str(folder)

    report = DatasetValidator().validate(config)

    assert report.is_valid, [issue.message for issue in report.errors]
    assert report.stats["ok_train"]["image_count"] == 6

    (folder / "notes.txt").write_text("still rejected", encoding="utf-8")
    assert not DatasetValidator().validate(config).is_valid


def test_start_is_locked_until_enough_good_images_are_selected(application, window: MainWindow, tmp_path: Path) -> None:
    home = window.home_page
    assert not home.quick_start_button.isEnabled()

    home.set_good_folder(tmp_path / "good", 3)
    assert not home.quick_start_button.isEnabled()
    assert home.quick_status_label.property("state") == "error"

    home.set_good_folder(tmp_path / "good", 12)
    assert home.quick_start_button.isEnabled()
    assert home.quick_status_label.property("state") == "warning"

    home.set_good_folder(tmp_path / "good", 80)
    home.set_defect_folder(tmp_path / "defect", 9)
    assert home.quick_status_label.text() == "Ready to train."
    assert home.quick_status_label.property("state") == "info"

    home.clear_defect_button.click()
    assert home.defect_folder() is None

    home.set_training_running(True)
    assert not home.quick_start_button.isEnabled()


def test_quick_train_creates_the_project_and_starts_training_from_two_folders(
    application, window: MainWindow, tmp_path: Path, monkeypatch
) -> None:
    good = _write_images(tmp_path / "line_a" / "ok", 12)
    defect = _write_images(tmp_path / "line_a" / "defects", 4, color=(200, 30, 30))
    original_good = sorted(path.name for path in good.iterdir())
    started: list[Path] = []
    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(window.training_controller, "start", lambda snapshot: started.append(Path(snapshot)))
    monkeypatch.setattr(
        main_window_module.QMessageBox, "warning", lambda _parent, title, text, *_args: warnings.append((title, text))
    )
    window.home_page.set_good_folder(good, count_supported_images(good))
    window.home_page.set_defect_folder(defect, count_supported_images(defect))
    window._quick_selection_pending = True
    assert window.current_project is None

    window.home_page.quick_start_button.click()
    _wait_for_background(window)

    assert not warnings
    project = window.current_project
    assert project is not None
    # The generic folder name "ok" is replaced by its parent so projects stay recognisable.
    assert project.name == "line_a"
    train_folder = project.dataset.folders[DatasetRole.OK_TRAIN]
    defect_folder = project.dataset.folders[DatasetRole.NG_TEST]
    assert Path(train_folder.path) == good and train_folder.import_mode is FolderImportMode.REFERENCE
    assert Path(defect_folder.path) == defect and defect_folder.import_mode is FolderImportMode.REFERENCE
    assert (train_folder.image_count, defect_folder.image_count) == (12, 4)
    # Source images are used in place and left exactly as they were.
    assert sorted(path.name for path in good.iterdir()) == original_good
    assert not any((project.root_path / "dataset" / "ok_train").glob("*.png"))
    assert project.training.model_name == "super_add"
    assert project.training.superadd_backbone_id == get_preset("standard").superadd_backbone_id
    assert len(started) == 1 and started[0].name == "launch_snapshot.json" and started[0].is_file()
    assert window.navigation.currentRow() == [title for title, _ in window.PAGE_DEFINITIONS].index("Training")
    # Reloading from disk gives the same project: the choices were saved, not only shown.
    reloaded = ProjectManager(tmp_path / "projects").load_project(project.root_path)
    assert reloaded.training.model_name == "super_add"
    assert Path(reloaded.dataset.folders[DatasetRole.OK_TRAIN].path) == good


def test_quick_train_uses_a_new_name_when_the_project_folder_exists(
    application, window: MainWindow, tmp_path: Path
) -> None:
    good = tmp_path / "Bracket 7"
    assert window._quick_project_name(good) == "Bracket 7"
    window.project_manager.create_project("Bracket 7")
    assert window._quick_project_name(good) == "Bracket 7_2"


def test_quick_train_reports_dataset_problems_instead_of_starting(
    application, window: MainWindow, tmp_path: Path, monkeypatch
) -> None:
    good = _write_images(tmp_path / "parts", 8)
    (good / "broken.png").write_bytes(b"not an image")
    started: list[object] = []
    warnings: list[tuple[str, str]] = []
    monkeypatch.setattr(window.training_controller, "start", started.append)
    monkeypatch.setattr(
        main_window_module.QMessageBox, "warning", lambda _parent, title, text, *_args: warnings.append((title, text))
    )
    window.home_page.set_good_folder(good, count_supported_images(good))
    window.home_page.set_preset("quick")

    window._start_quick_training()
    _wait_for_background(window)

    assert not started
    assert len(warnings) == 1
    assert "Corrupt image (broken.png)" in warnings[0][1]


def test_quick_train_keeps_custom_advanced_model_and_copied_dataset(
    application, window: MainWindow, tmp_path: Path, monkeypatch
) -> None:
    project = window.project_manager.create_project("existing")
    copied = _write_images(project.root_path / "dataset" / "ok_train", 10)
    project.dataset.folders[DatasetRole.OK_TRAIN].path = str(copied)
    project.dataset.folders[DatasetRole.OK_TRAIN].import_mode = FolderImportMode.COPY
    project.dataset.folders[DatasetRole.OK_TRAIN].image_count = 10
    project.training.model_name = "patchcore"
    window.project_manager.save_project(project)
    monkeypatch.setattr(window, "_start_training", lambda: None)

    window._set_current_project(project)

    assert window.home_page.good_folder() == copied
    assert window.home_page.selected_preset_key() == CUSTOM_PRESET_KEY

    window._start_quick_training()

    assert project.training.model_name == "patchcore"
    assert project.dataset.folders[DatasetRole.OK_TRAIN].import_mode is FolderImportMode.COPY

    window.home_page.set_preset("quick")
    window._start_quick_training()

    assert project.training.model_name == "padim"


# -------------------------------------------------------------------- results


@pytest.mark.parametrize(
    ("status", "metrics", "state", "expected"),
    [
        (
            "PASS",
            {"NG Tested": 10, "NG Detected": 10, "OK Tested": 20, "OK Correct": 20},
            "info",
            "Result: PASS.",
        ),
        ("FAIL", {"NG Tested": 10, "NG Detected": 7, "OK Tested": 20, "OK Correct": 20}, "error", "Result: FAIL."),
        (
            "NOT VERIFIED",
            {"NG Tested": "NOT MEASURED", "NG Detected": "NOT MEASURED", "OK Tested": 6, "OK Correct": 6},
            "warning",
            "Result: trained, but not verified.",
        ),
        ("WARNING", {"NG Tested": 2, "NG Detected": 2, "OK Tested": 3, "OK Correct": 3}, "warning", "Result: needs review."),
    ],
)
def test_results_show_a_plain_language_verdict_that_home_mirrors(
    application, window: MainWindow, tmp_path: Path, status: str, metrics: dict, state: str, expected: str
) -> None:
    run = TrainingRun(
        run_name="run", run_dir=str(tmp_path), model_name="SuperADD", device="cuda", quality_status=status, metrics=metrics
    )

    window.results_page.set_training_run(run)

    summary = window.results_page.result_summary_label
    assert summary.text().startswith(expected)
    assert summary.property("state") == state
    assert not summary.isHidden()
    assert f"Good images passed: {metrics['OK Correct']} / {metrics['OK Tested']}" in summary.text()
    assert ("Defects detected:" in summary.text()) is isinstance(metrics["NG Tested"], int)
    assert window.home_page.last_result_label.text() == summary.text()
    assert not window.home_page.last_result_group.isHidden()

    window.set_ui_language("ja")
    assert window.results_page.result_summary_label.text().startswith("結果: ")
    assert window.home_page.last_result_label.text().startswith("結果: ")
    assert "正常画像の合格: " in window.home_page.last_result_label.text()

    window.results_page.clear_results()
    assert window.results_page.result_summary_label.isHidden()
    assert window.home_page.last_result_group.isHidden()


def test_completed_run_stays_on_results_after_the_project_views_refresh(
    application, window: MainWindow, tmp_path: Path
) -> None:
    """A run records its resolved-plan hash; it must be matched through the manifest's policy hash."""
    import json

    from app.core.preprocessing_contract import preprocessing_hash
    from app.core.result_parser import ResultParser
    from app.ui.main_window import inspection_region_hash

    project = window.project_manager.create_project("kept")
    run_dir = project.root_path / "runs" / "2026-01-01_00-00-00_super_add"
    run_dir.mkdir(parents=True)
    run = TrainingRun(
        run_name=run_dir.name,
        run_dir=str(run_dir),
        model_name="SuperADD",
        device="cuda",
        quality_status="PASS",
        inspection_region_hash=inspection_region_hash(project.inspection_region),
        preprocessing_hash="a" * 64,  # resolved plan hash, deliberately not the project policy hash
        metrics={"NG Tested": 12, "NG Detected": 12, "OK Tested": 15, "OK Correct": 15},
    )
    ResultParser().write_training_run(run_dir / "results.json", run)
    manifest = {"preprocessing_contract": {"project_policy_sha256": preprocessing_hash(project.preprocessing)}}
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    window._set_current_project(project)

    assert window.results_page.current_run is not None
    assert window.results_page.result_summary_label.text().startswith("Result: PASS.")
    assert not window.home_page.last_result_group.isHidden()

    # A run trained under a different preprocessing policy is not presented as current.
    manifest["preprocessing_contract"]["project_policy_sha256"] = "b" * 64
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    window._refresh_project_views()

    assert window.results_page.current_run is None
    assert window.home_page.last_result_group.isHidden()


# ----------------------------------------------------------- runtime libraries


@pytest.mark.skipif(sys.platform != "win32", reason="Visual C++ runtime load order is a Windows concern")
def test_pytorch_loads_after_qt_in_a_fresh_process() -> None:
    """PySide6 bundles an older msvcp140.dll; the package must load a current one first."""
    result = subprocess.run(
        [sys.executable, "-c", "import app; import PySide6.QtWidgets; import torch; print(torch.__version__)"],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[1],
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
