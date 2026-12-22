"""Workflow sections preserve operator choices and translation state."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from PySide6.QtWidgets import QApplication
from app.core.project_manager import ProjectManager
from app.core.settings_manager import SettingsManager
from app.ui.main_window import MainWindow

def test_workflow_buttons_follow_project_state(tmp_path):
    app=QApplication.instance() or QApplication([])
    manager=ProjectManager(tmp_path)
    window=MainWindow(SettingsManager(),manager)
    assert window.continue_button.text()=='Create Project'
    assert not window.back_button.isEnabled()
    window._set_current_project(manager.create_project('workflow'))
    assert window.continue_button.text()=='Continue'
    # Simple mode steps from Home over Camera to Training; the settings pages stay hidden.
    page=lambda: window.PAGE_DEFINITIONS[window.navigation.currentRow()][0]
    assert not window.advanced_mode
    window.continue_button.click()
    assert page()=='Camera'
    window.continue_button.click()
    assert page()=='Training'
    window.back_button.click()
    window.back_button.click()
    assert window.navigation.currentRow()==0
    window.set_advanced_mode(True)
    window.continue_button.click()
    window.continue_button.click()
    assert page()=='Dataset'
    window.back_button.click()
    window.back_button.click()
    assert window.navigation.currentRow()==0
    window.navigation.setCurrentRow(window.navigation.count()-1)
    assert not window.continue_button.isEnabled()
    window.close()

def test_advanced_toggle_and_tabs_preserve_values_and_translate(tmp_path):
    app=QApplication.instance() or QApplication([])
    window=MainWindow(SettingsManager(),ProjectManager(tmp_path))
    window.set_advanced_mode(True)
    config=window.config_page
    config.max_epochs_spin.setValue(17)
    config.advanced_toggle.setChecked(True)
    assert not config.advanced_content.isHidden()
    config.advanced_toggle.setChecked(False)
    assert config.advanced_content.isHidden()
    assert config.max_epochs_spin.value()==17
    window.inference_page.section_tabs.setCurrentIndex(2)
    window.set_ui_language('ja')
    assert window.inference_page.section_tabs.tabText(2)=='ベンチマーク'
    assert window.results_page.result_tabs.tabText(1) == '速度テスト'
    assert window.results_page.result_tabs.tabText(2)=='概要'
    window.set_ui_language('en')
    assert window.inference_page.section_tabs.tabText(2)=='Benchmark'
    assert window.results_page.result_tabs.tabText(2)=='Overview'
    assert window.inference_page.section_tabs.currentIndex()==2
    window.close()


def test_elapsed_timer_resets_and_stops_with_terminal_state(tmp_path):
    app = QApplication.instance() or QApplication([])
    window = MainWindow(SettingsManager(), ProjectManager(tmp_path))
    window.training_page.elapsed_time_label.setText("01:23:45")
    window._set_training_running(True)
    assert window.training_page.elapsed_time_label.text() == "00:00:00"
    assert window._elapsed_timer.isActive()
    assert not window.config_page.isEnabled()
    window._set_training_running(False)
    assert not window._elapsed_timer.isActive()
    assert window.config_page.isEnabled()
    window.close()
