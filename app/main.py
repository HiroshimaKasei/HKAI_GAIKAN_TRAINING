"""Application entrypoint."""

from __future__ import annotations

import logging
from pathlib import Path
import sys

from app.core.project_manager import ProjectManager
from app.core.settings_manager import SettingsManager


def configure_logging() -> None:
    """Configure root logging."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def _install_title_bar_theming(app: object) -> None:
    """Keep native Windows title bars in step with the dark or light theme."""
    from app.ui.window_chrome import install_title_bar_theming

    install_title_bar_theming(app)


def main() -> int:
    """Start the desktop application."""
    configure_logging()
    try:
        from PySide6.QtCore import QSettings, Qt
        from PySide6.QtGui import QIcon
        from PySide6.QtWidgets import QApplication
    except Exception as exc:
        logging.exception("PySide6 is unavailable")
        print(
            "PySide6 is not installed. Run scripts/setup.ps1 to create a supported environment.",
            file=sys.stderr,
        )
        print(str(exc), file=sys.stderr)
        return 1

    from app.ui.main_window import MainWindow
    from app.ui.styles import apply_theme

    QApplication.setOrganizationName("AnomalibTrainer")
    QApplication.setApplicationName("AnomalibTrainer")
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_DontUseNativeDialogs)
    app = QApplication(sys.argv)
    application_icon = QIcon(str(Path(__file__).resolve().parent / "ui" / "assets" / "aigaikan_training.ico"))
    app.setWindowIcon(application_icon)
    app.setApplicationDisplayName("Anomalib Trainer")
    app.setStyle("Fusion")
    settings_manager = SettingsManager()
    settings_manager.app_data_directory().mkdir(parents=True, exist_ok=True)
    settings_manager.default_projects_directory().mkdir(parents=True, exist_ok=True)
    # Language, theme and Simple/Advanced mode are remembered between sessions.
    preferences = settings_manager.load_ui_preferences()
    app.setProperty("ui_theme", preferences.theme)
    apply_theme(app, preferences.theme)
    _install_title_bar_theming(app)
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    window = MainWindow(
        settings_manager=settings_manager,
        project_manager=ProjectManager(settings_manager.default_projects_directory()),
        ui_preferences=preferences,
        recent_projects=settings_manager.load_recent_projects(),
    )
    window.ui_preferences_changed.connect(settings_manager.save_ui_preferences)
    window.recent_projects_changed.connect(settings_manager.save_recent_projects)
    window.setWindowIcon(application_icon)
    window.showMaximized()
    # Looks for a usable GPU in a separate short-lived process; the window does not wait for it.
    window.start_hardware_probe()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
