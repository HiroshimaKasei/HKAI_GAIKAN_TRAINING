"""Dataset page: one tab per folder with an image explorer and a check tab; it shows, it never edits."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from app.core.dataset_manager import DatasetManager
from app.core.image_explorer import NG, OK, collect_folder_images
from app.core.project_manager import ProjectManager
from app.core.settings_manager import SettingsManager
from app.models.dataset_config import DatasetConfig, DatasetRole, FolderImportMode
from app.ui.localization import UiTranslator
from app.ui.main_window import MainWindow
from app.ui.pages.dataset_page import CHECK_TAB, FOLDER_TABS, DatasetPage
from app.ui.styles import DARK_THEME, LIGHT_THEME, theme_colors
from scripts.capture_ui_matrix import inspect_page

ROLE_KEYS = ["ok_train", "ok_validation", "ng_validation", "ok_test", "ng_test", "masks"]


def _images(folder: Path, names: list[str], color: tuple[int, int, int] = (40, 160, 90)) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for index, name in enumerate(names):
        # Every picture differs: identical files in two groups are (rightly) reported as leakage.
        Image.new("RGB", (96, 64), color=(color[0], color[1], color[2] + index)).save(folder / name)
    return folder


@pytest.fixture()
def dataset(tmp_path: Path) -> tuple[DatasetConfig, Path, Path, Path]:
    good = _images(tmp_path / "good", [f"good_{index}.png" for index in range(5)])
    defect = _images(tmp_path / "defect", ["scratch.png", "dent.png", "stain.png"], color=(200, 40, 40))
    masks = tmp_path / "masks"
    masks.mkdir()
    Image.new("L", (96, 64), color=255).save(masks / "scratch_mask.png")
    Image.new("L", (96, 64), color=255).save(masks / "dent.png")
    (good / "notes.txt").write_text("not an image", encoding="utf-8")
    config = DatasetConfig()
    manager = DatasetManager()
    manager.assign_folder(config, DatasetRole.OK_TRAIN, good, FolderImportMode.REFERENCE)
    manager.assign_folder(config, DatasetRole.NG_TEST, defect, FolderImportMode.REFERENCE)
    manager.assign_folder(config, DatasetRole.MASKS, masks, FolderImportMode.REFERENCE)
    return config, good, defect, masks


@pytest.fixture()
def application():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def page(application):
    widget = DatasetPage()
    widget.resize(1400, 900)
    widget.show()
    yield widget
    widget.stop()
    widget.close()
    widget.deleteLater()


def _fill(page: DatasetPage, dataset) -> None:
    """Do what the window does: write the folder labels, then deliver the listing."""
    config, _good, _defect, _masks = dataset
    page.set_project_open(True)
    for role, folder in config.folders.items():
        page.role_widgets[role.value]["path"].setText(folder.path or "-")
    page.update_folder_summaries()
    page.set_folder_images(collect_folder_images(config))


# ---------------------------------------------------------------------- core


def test_folder_listing_keeps_every_folder_apart_and_finds_masks(dataset, tmp_path: Path) -> None:
    config, good, defect, masks = dataset

    folders = collect_folder_images(config)

    assert sorted(folders) == ["masks", "ng_test", "ok_train"]
    assert [image.path.name for image in folders["ok_train"]] == [f"good_{index}.png" for index in range(5)]
    assert {image.ground_truth for image in folders["ok_train"]} == {OK}
    assert {image.ground_truth for image in folders["ng_test"]} == {NG}
    # A mask picture has no ground truth of its own.
    assert {image.ground_truth for image in folders["masks"]} == {""}
    by_name = {image.path.name: image for image in folders["ng_test"]}
    assert by_name["scratch.png"].mask_path == (masks / "scratch_mask.png").resolve()
    assert by_name["dent.png"].mask_path == (masks / "dent.png").resolve()
    assert by_name["stain.png"].mask_path is None
    assert all(image.mask_path is None for image in folders["ok_train"])

    # The same folder chosen for two uses is listed under both (the check reports the reuse).
    DatasetManager().assign_folder(config, DatasetRole.OK_TEST, good, FolderImportMode.REFERENCE)
    assert len(collect_folder_images(config)["ok_test"]) == 5

    # Reading never changes the folders, and a missing or cancelled read is simply shorter.
    assert sorted(path.name for path in good.iterdir()) == [*(f"good_{index}.png" for index in range(5)), "notes.txt"]
    config.folders[DatasetRole.NG_TEST].path = str(tmp_path / "gone")
    assert "ng_test" not in collect_folder_images(config)
    assert collect_folder_images(config, cancelled=lambda: True) == {}


# ---------------------------------------------------------------------- page


def test_page_has_one_tab_per_folder_and_a_check_tab(page: DatasetPage) -> None:
    assert list(page.tab_buttons) == [*ROLE_KEYS, CHECK_TAB]
    assert [key for _title, key in page.ROLES] == ROLE_KEYS
    # The window relies on these widgets for every folder.
    for key in ROLE_KEYS:
        assert {"path", "count", "invalid", "resolution", "color", "import_button", "browse_button"} <= set(
            page.role_widgets[key]
        )

    assert page.current_tab() == "ok_train"
    assert page.tab_buttons["ok_train"].isChecked()
    assert [key for key, card in page.folder_cards.items() if card.isVisible()] == ["ok_train"]

    page.tab_buttons["ng_test"].click()
    assert page.current_tab() == "ng_test"
    assert [key for key, card in page.folder_cards.items() if card.isVisible()] == ["ng_test"]
    assert page.folder_view.isVisible() and not page.check_view.isVisible()

    page.show_check_tab()
    assert page.current_tab() == CHECK_TAB
    assert page.check_view.isVisible() and not page.folder_view.isVisible()
    assert page.validate_button.isVisible() and page.clear_button.isVisible()

    page.show_tab("masks")
    assert page.role_widgets["masks"]["path"].isVisible()
    assert page.current_tab() == "masks"
    page.show_tab("no such tab")
    assert page.current_tab() == "masks"


def test_tabs_can_be_reached_and_changed_with_the_keyboard(application, page: DatasetPage) -> None:
    first = page.tab_buttons["ok_train"]
    assert all(button.focusPolicy() == Qt.FocusPolicy.StrongFocus for button in page.tab_buttons.values())
    assert all(button.accessibleName() for button in page.tab_buttons.values())
    page.activateWindow()
    QTest.qWaitForWindowActive(page)
    first.setFocus()
    if QApplication.focusWidget() is not first:
        pytest.skip("this platform gives no keyboard focus to test windows")

    QTest.keyClick(first, Qt.Key.Key_Right)

    assert page.current_tab() == "ok_validation"
    assert page.folder_cards["ok_validation"].isVisible()


def test_tabs_tell_what_each_folder_holds(page: DatasetPage, dataset) -> None:
    page.set_project_open(True)
    page.update_folder_summaries()
    train = page.tab_buttons["ok_train"]
    assert (train.title(), train.detail(), train.state()) == ("Good · Training", "Required: choose a folder", "warning")
    assert page.tab_buttons["ok_test"].detail() == "Optional · Not selected"
    assert page.tab_buttons["ng_test"].detail() == "Recommended · Not selected"
    assert page.tab_buttons[CHECK_TAB].detail() == "Not checked yet"
    # The folder still to choose is the highlighted action.
    assert page.role_widgets["ok_train"]["import_button"].objectName() == "PrimaryButton"

    _fill(page, dataset)

    assert (train.detail(), train.state()) == ("5 images", "")
    assert page.tab_buttons["ng_test"].detail() == "3 images"
    assert page.tab_buttons["masks"].detail() == "2 images"
    assert page.tab_buttons["ok_validation"].detail() == "Optional · Not selected"
    assert page.role_widgets["ok_train"]["import_button"].objectName() == ""
    assert page.role_widgets["ok_validation"]["import_button"].objectName() == "PrimaryButton"
    # Every tab is as wide as the widest, so the row reads as one control.
    assert len({button.sizeHint().width() for button in page.tab_buttons.values()}) == 1


def test_explorer_lists_the_shown_folder_and_explains_empty_states(page: DatasetPage, dataset) -> None:
    config, good, defect, _masks = dataset
    assert page.empty_label.text() == "Open or create a project to see its images."
    assert not page.splitter.isVisible()

    page.set_project_open(True)
    assert page.empty_label.text().startswith("No folder is selected for this tab yet.")
    page.role_widgets["ok_train"]["path"].setText(str(good))
    page.set_images_loading()
    assert page.empty_label.text() == "Reading the image folders..."

    _fill(page, dataset)
    assert not page.empty_label.isVisible() and page.splitter.isVisible()
    assert [image.path.name for image in page.shown_images()] == [f"good_{index}.png" for index in range(5)]
    assert page.summary_label.text() == "Showing 5 / 5"
    assert page.current_image().path == (good / "good_0.png").resolve()
    assert page.file_label.text() == "good_0.png"
    assert page.size_label.text() == "96 x 64"
    assert not page.preview.pixmap().isNull()
    assert not page.mask_label.isVisible()  # good images have no mask

    page.search_edit.setText("GOOD_3")
    assert [image.path.name for image in page.shown_images()] == ["good_3.png"]
    assert page.summary_label.text() == "Showing 1 / 5"
    page.search_edit.setText("nothing like this")
    assert page.empty_label.text() == "No images match the search."

    # Another tab starts without the search of the previous one.
    page.show_tab("ng_test")
    assert page.search_edit.text() == ""
    assert sorted(image.path.name for image in page.shown_images()) == ["dent.png", "scratch.png", "stain.png"]
    assert page.mask_label.isVisible()
    assert page.select_path((defect / "scratch.png").resolve())
    assert page.mask_label.text() == "Mask found"
    assert page.select_path((defect / "stain.png").resolve())
    assert page.mask_label.text() == "No mask"

    page.show_tab("ok_test")
    assert page.empty_label.text().startswith("No folder is selected for this tab yet.")
    page.role_widgets["ok_test"]["path"].setText(str(good.parent / "empty"))
    page.update_folder_summaries()
    assert page.empty_label.text() == "No images were found in this folder."

    page.set_project_open(False)
    assert page.shown_images() == []
    assert page.empty_label.text() == "Open or create a project to see its images."


def test_check_tab_reports_the_result_and_the_split(page: DatasetPage) -> None:
    check = page.tab_buttons[CHECK_TAB]
    assert page.validation_summary_text() == "Not checked yet. Click Validate Dataset."
    assert "after the dataset is checked" in page.effective_split_text()

    page.set_validation_rows([("error", "ok_train", "Corrupt image", "C:/data/a.png")])
    page.set_validation_summary(1, 2)
    assert page.validation_table.rowCount() == 1
    assert page.validation_table.item(0, 2).text() == "Corrupt image"
    assert page.validation_summary_text().startswith("1 error(s), 2 warning(s).")
    assert (check.detail(), check.state()) == ("1 error(s)", "error")
    assert page.check_banner.property("state") == "error"

    page.set_validation_summary(0, 3)
    assert (check.detail(), check.state()) == ("3 warning(s)", "warning")
    assert "Training is possible" in page.validation_summary_text()

    page.set_validation_summary(0, 0)
    assert (check.detail(), check.state()) == ("No problems", "ok")
    assert page.validation_summary_text() == "No problems found. The dataset is ready for training."

    counts = {"training": {"ok": 48, "ng": 0}, "validation": {"ok": 6, "ng": 7}, "final_test": {"ok": 6, "ng": 7}}
    page.set_effective_split(counts, 42, "deterministic_partition")
    assert page.split_tiles["training"].value_label.text() == "OK 48"
    assert page.split_tiles["validation"].value_label.text() == "OK 6  ·  NG 7"
    assert page.split_tiles["final_test"].value_label.text() == "OK 6  ·  NG 7"
    assert "Split Seed: 42" in page.split_note.text() and "deterministic_partition" in page.split_note.text()

    page.set_effective_split(None, error="At least two OK training images are required to create a split.")
    assert page.split_tiles["training"].value_label.text() == "-"
    assert page.split_note.text().startswith("Split unavailable: At least two OK")

    page.clear_validation()
    assert page.validation_table.rowCount() == 0
    assert (check.detail(), check.state()) == ("Not checked yet", "")
    assert page.split_tiles["final_test"].value_label.text() == "-"


def test_page_texts_follow_the_language(page: DatasetPage, dataset) -> None:
    translator = UiTranslator()
    page.set_translator(translator.text)
    _fill(page, dataset)
    page.set_validation_summary(0, 1)
    english = {key: (button.title(), button.detail()) for key, button in page.tab_buttons.items()}

    translator.set_language("ja")
    translator.apply(page)
    page.retranslate()

    assert page.tab_buttons["ok_train"].title() == "正常 · 学習"
    assert page.tab_buttons["ok_train"].detail() == "5 枚"
    assert page.tab_buttons["ok_test"].detail() == "任意 · 未選択"
    assert page.tab_buttons[CHECK_TAB].detail() == "1 件の警告"
    assert page.role_widgets["ok_train"]["title"].text() == "学習用の正常画像"
    assert page.validate_button.text() == "データセットを検証"
    assert page.summary_label.text() == "表示 5 / 5"
    # Every text of every tab has a Japanese entry.
    for tab in FOLDER_TABS:
        for source in (tab.tab_title, tab.title, tab.description, tab.requirement):
            assert translator.text(source) != source, source

    translator.set_language("en")
    translator.apply(page)
    page.retranslate()
    assert {key: (button.title(), button.detail()) for key, button in page.tab_buttons.items()} == english
    assert page.role_widgets["ok_train"]["title"].text() == "Good images for training"


def test_tab_buttons_paint_in_both_themes(application, page: DatasetPage) -> None:
    previous = application.property("ui_theme")
    try:
        for theme in (DARK_THEME, LIGHT_THEME):
            application.setProperty("ui_theme", theme)
            colors = theme_colors(theme)
            page.show_tab("ok_train")
            checked = page.tab_buttons["ok_train"].grab().toImage()
            plain = page.tab_buttons["ng_test"].grab().toImage()
            # The selected tab is filled with the accent surface, the others with the card colour.
            assert checked.pixelColor(checked.width() - 12, 8).name() == colors["accent_surface"], theme
            assert plain.pixelColor(plain.width() - 12, 8).name() == colors["surface"], theme
            # The mark carries the meaning in letters as well as in colour.
            assert checked.pixelColor(16, checked.height() // 2).name() == colors["series_good"], theme
            assert plain.pixelColor(16, plain.height() // 2).name() == colors["series_ng"], theme
            assert not page.tab_buttons[CHECK_TAB].grab().isNull()
            assert not page.tab_buttons["masks"].grab().isNull()
    finally:
        application.setProperty("ui_theme", previous)


# -------------------------------------------------------------------- window


def _window(tmp_path: Path) -> tuple[MainWindow, ProjectManager]:
    manager = ProjectManager(tmp_path / "projects")
    window = MainWindow(SettingsManager(), manager)
    window.set_advanced_mode(True, notify=False)
    return window, manager


def test_window_lists_folder_images_in_the_background(application, dataset, tmp_path: Path) -> None:
    config, good, _defect, _masks = dataset
    window, manager = _window(tmp_path)
    project = manager.create_project("dataset tabs")
    project.dataset = config
    window._set_current_project(project)
    page = window.dataset_page
    before = (project.root_path / "project.json").read_bytes()

    # Nothing is listed until the page is opened; then the folders are read on a worker thread.
    assert page.folder_images("ok_train") == []
    window._show_page("Dataset")
    assert "dataset_images" in window._quiet_tasks
    assert window.wait_for_background_reads()
    assert len(page.folder_images("ok_train")) == 5
    assert len(page.folder_images("ng_test")) == 3
    assert page.tab_buttons["ok_train"].detail() == "5 images"
    assert page.role_widgets["ok_train"]["path"].text() == str(good)

    # A new file shows up after Refresh, without anything being written to the project.
    Image.new("RGB", (96, 64), color=(40, 160, 90)).save(good / "good_new.png")
    page.refresh_button.click()
    assert window.wait_for_background_reads()
    assert len(page.folder_images("ok_train")) == 6
    assert (project.root_path / "project.json").read_bytes() == before

    window.set_ui_language("ja")
    assert page.tab_buttons["ok_train"].detail() == "6 枚"
    window.close()
    assert not window._quiet_tasks


def test_window_shows_the_check_and_forgets_it_for_another_project(application, dataset, tmp_path: Path) -> None:
    config, _good, _defect, _masks = dataset
    window, manager = _window(tmp_path)
    project = manager.create_project("first")
    project.dataset = config
    window._set_current_project(project)
    page = window.dataset_page

    report = window._validate_dataset(show_dialog=False)

    assert report is not None
    assert page.validation_summary_text().startswith(f"{len(report.errors)} error(s), {len(report.warnings)} warning(s)")
    assert page.validation_table.rowCount() == len(report.errors) + len(report.warnings)
    assert page.split_tiles["training"].value_label.text().startswith("OK ")
    assert "Split Seed" in page.split_note.text()
    assert page.role_widgets["ok_train"]["count"].text() == "5"

    # Refreshing the views of the same project keeps the result; another project starts clean.
    window._refresh_project_views()
    assert page.tab_buttons[CHECK_TAB].detail() != "Not checked yet"
    window._set_current_project(manager.create_project("second"))
    assert page.tab_buttons[CHECK_TAB].detail() == "Not checked yet"
    assert page.validation_table.rowCount() == 0
    assert page.split_tiles["training"].value_label.text() == "-"
    assert page.tab_buttons["ok_train"].detail() == "Required: choose a folder"

    window._clear_dataset()
    assert page.validation_summary_text() == "Not checked yet. Click Validate Dataset."
    window.close()


@pytest.mark.parametrize("language", ["en", "ja"])
@pytest.mark.parametrize("width,height", [(1920, 1000), (1280, 720), (853, 480)])
def test_every_tab_fits_the_window_and_keeps_its_actions_reachable(
    application, dataset, tmp_path: Path, language: str, width: int, height: int
) -> None:
    config, _good, _defect, _masks = dataset
    window, manager = _window(tmp_path)
    project = manager.create_project("layout")
    project.dataset = config
    window._set_current_project(project)
    window.set_ui_language(language)
    window.resize(width, height)
    window.show()
    try:
        window._show_page("Dataset")
        assert window.wait_for_background_reads()
        page = window.dataset_page
        long_path = "C:/検査データ/" + "production lot long path/" * 12 + "images"
        area = window.page_scroll_areas["Dataset"]
        for key in page.tab_buttons:
            page.show_tab(key)
            if key != CHECK_TAB:
                page.role_widgets[key]["path"].setText(long_path)
                page.update_folder_summaries()
            application.processEvents()
            assert inspect_page(area) == {"horizontal_overflow": 0, "unreachable_actions": []}, (key, area.viewport().size())
    finally:
        window.close()
        window.deleteLater()
        application.processEvents()


def test_selected_image_survives_a_refresh_but_not_another_project(page: DatasetPage, dataset) -> None:
    config, good, _defect, _masks = dataset
    _fill(page, dataset)
    wanted = (good / "good_3.png").resolve()
    assert page.select_path(wanted)

    # The window refreshes the page after every check and import.
    page.set_project_open(True)
    page.update_folder_summaries()
    page.set_folder_images(collect_folder_images(config))
    assert page.current_image().path == wanted

    page.set_project_open(False)
    assert page.current_image() is None
    assert page.folder_images("ok_train") == []
