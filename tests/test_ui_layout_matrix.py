"""Regression for controls below a short preprocessing viewport."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import pytest
from PySide6.QtWidgets import QApplication
from app.ui.main_window import MainWindow
from app.ui.pages.preprocess_images_page import PreprocessImagesPage

@pytest.mark.parametrize('height', [400, 600, 800])
def test_preprocessing_settings_can_be_scrolled_into_view(height):
    app = QApplication.instance() or QApplication([])
    page = PreprocessImagesPage()
    area = MainWindow._create_page_scroll_area(page)
    area.resize(760, height)
    area.show()
    app.processEvents()
    target = page.settings_scroll_area
    area.ensureWidgetVisible(target)
    app.processEvents()
    assert area.viewport().rect().intersects(target.rect().translated(target.mapTo(area.viewport(), target.rect().topLeft())))
    if area.verticalScrollBar().maximum():
        assert area.verticalScrollBar().isVisible()
    area.close()

from pathlib import Path
from app.core.project_manager import ProjectManager
from app.core.settings_manager import SettingsManager
from app.ui.styles import APP_STYLE
from scripts.capture_ui_matrix import MATRIX, inspect_page

@pytest.mark.parametrize('language', ['en', 'ja'])
@pytest.mark.parametrize('width,height,scale', MATRIX)
def test_all_pages_actions_reachable(tmp_path: Path, language, width, height, scale):
    app = QApplication.instance() or QApplication([])
    if app.styleSheet() != APP_STYLE:
        app.setStyleSheet(APP_STYLE)
    window = MainWindow(SettingsManager(), ProjectManager(tmp_path))
    window.language_combo.setCurrentIndex(window.language_combo.findData(language))
    for widgets in window.dataset_page.role_widgets.values():
        widgets['path'].setText('C:/検査データ/' + 'production lot long path/' * 12 + 'images')
    window.resize(int(width / scale), int((height - 80) / scale))
    window.show()
    try:
        for index, (title, _) in enumerate(window.PAGE_DEFINITIONS):
            window.navigation.setCurrentRow(index)
            app.processEvents()
            result = inspect_page(window.page_scroll_areas[title])
            assert window.width() == int(width / scale)
            assert result == {'horizontal_overflow': 0, 'unreachable_actions': []}, (title, result, window.page_scroll_areas[title].viewport().size(), window.page_instances[title].minimumSizeHint(), window.page_instances[title].size())
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()
