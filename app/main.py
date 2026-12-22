"""Application entrypoint.

``python -m app.main`` opens the window directly.  The desktop shortcut starts ``app.launcher``
instead, which first looks for a newer version and then calls :func:`main` with the loading page
it is already showing.
"""

from __future__ import annotations

import importlib
import logging
from pathlib import Path
import sys

from app.core.settings_manager import SettingsManager
from app.version import APP_NAME

# Persistent identifiers: they name the settings folder, so they keep their original value.
ORGANIZATION_NAME = "AnomalibTrainer"
APPLICATION_NAME = "AnomalibTrainer"


def configure_logging() -> None:
    """Configure root logging."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def _create_project_manager(projects_directory: Path) -> object:
    """Create the project manager.

    Imported here, not at the top: it pulls in PyTorch (seconds), and ``app.launcher`` imports
    this module before it can show the loading page.
    """
    from app.core.project_manager import ProjectManager

    return ProjectManager(projects_directory)


def _install_title_bar_theming(app: object) -> None:
    """Keep native Windows title bars in step with the dark or light theme."""
    from app.ui.window_chrome import install_title_bar_theming

    install_title_bar_theming(app)


def create_application() -> object:
    """Create the QApplication with the application's name, icon and widget style."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    QApplication.setOrganizationName(ORGANIZATION_NAME)
    QApplication.setApplicationName(APPLICATION_NAME)
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_DontUseNativeDialogs)
    app = QApplication(sys.argv)
    app.setWindowIcon(QIcon(str(_application_icon_path())))
    app.setApplicationDisplayName(APP_NAME)
    app.setStyle("Fusion")
    return app


def _application_icon_path() -> Path:
    return Path(__file__).resolve().parent / "ui" / "assets" / "aigaikan_training.ico"


def _show_loading_page(preferences: object) -> object | None:
    """Show the loading page in the saved language and theme; start-up continues without it on error."""
    try:
        from app.ui.loading_page import LoadingPage
        from app.ui.localization import UiTranslator

        translator = UiTranslator()
        translator.set_language(getattr(preferences, "language", "en"))
        page = LoadingPage(translator=translator, theme=getattr(preferences, "theme", "dark"))
        page.show_centered()
        return page
    except Exception:  # noqa: BLE001 - a cosmetic window must never stop the application from starting
        logging.exception("The loading page could not be shown")
        return None


# The worker thread that imports PyTorch needs at least the room the main thread has.
_IMPORT_THREAD_STACK_BYTES = 16 * 1024 * 1024


def _import_in_background(module_name: str) -> None:
    """Import ``module_name`` on a worker thread while this thread keeps the screen alive.

    Importing the main window pulls in PyTorch and Anomalib, which takes several seconds.  Done
    on the UI thread it stopped the loading page's animation and made Windows grey the window
    out as "not responding".  Here the import runs on a worker thread and this thread processes
    events until it has finished.  Only modules are imported there; no widget is created off the
    UI thread.

    A problem is only logged: the caller imports the module normally afterwards, which succeeds
    at once when this worked and raises the real error on the UI thread when it did not.
    """
    if module_name in sys.modules:
        return
    try:
        from PySide6.QtCore import QCoreApplication, QEventLoop, QThread

        if QCoreApplication.instance() is None:
            return

        class _ImportThread(QThread):
            def __init__(self) -> None:
                super().__init__()
                self.error: BaseException | None = None

            def run(self) -> None:  # noqa: D102 - Qt override
                try:
                    importlib.import_module(module_name)
                except BaseException as exc:  # noqa: BLE001 - reported by the import on the UI thread
                    self.error = exc

        thread = _ImportThread()
        thread.setStackSize(_IMPORT_THREAD_STACK_BYTES)
        loop = QEventLoop()
        thread.finished.connect(loop.quit)
        thread.start()
        loop.exec()
        thread.wait()
        if thread.error is not None:
            logging.warning("Loading %s in the background failed: %r", module_name, thread.error)
    except Exception:  # noqa: BLE001 - the normal import that follows is the fallback
        logging.exception("Could not load %s in the background", module_name)


def _loading_step(loading: object | None, step: str, state: str, detail: str = "") -> None:
    """Show ``state`` for ``step``; ``detail`` is an English sentence the page translates."""
    if loading is not None:
        translate = getattr(loading, "translate", None)
        loading.set_step(step, state, translate(detail) if detail and translate is not None else detail)


def main(application: object | None = None, loading: object | None = None) -> int:
    """Start the desktop application.

    ``application`` and ``loading`` are passed by ``app.launcher``, which created them to show
    the update check; without them this function creates its own.
    """
    configure_logging()
    try:
        from PySide6.QtCore import QSettings
        from PySide6.QtGui import QIcon
    except Exception as exc:
        logging.exception("PySide6 is unavailable")
        print(
            "PySide6 is not installed. Run 'Install AIGAIKAN Trainer.bat' to create a supported environment.",
            file=sys.stderr,
        )
        print(str(exc), file=sys.stderr)
        return 1

    from app.ui.styles import apply_theme

    app = application if application is not None else create_application()
    application_icon = QIcon(str(_application_icon_path()))
    app.setWindowIcon(application_icon)
    settings_manager = SettingsManager()
    settings_manager.app_data_directory().mkdir(parents=True, exist_ok=True)
    settings_manager.default_projects_directory().mkdir(parents=True, exist_ok=True)
    # Language, theme and Simple/Advanced mode are remembered between sessions.
    preferences = settings_manager.load_ui_preferences()
    app.setProperty("ui_theme", preferences.theme)
    apply_theme(app, preferences.theme)
    _install_title_bar_theming(app)
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    if loading is None:
        loading = _show_loading_page(preferences)
    _loading_step(loading, "load", "running", "Loading the AI libraries...")

    # The slow part of start-up (PyTorch, Anomalib): imported after the loading page is on screen
    # and off the UI thread, so the page keeps moving.  The import below then returns at once.
    _import_in_background("app.ui.main_window")
    from app.ui.main_window import MainWindow

    _loading_step(loading, "load", "running", "Preparing the screen...")
    window = MainWindow(
        settings_manager=settings_manager,
        project_manager=_create_project_manager(settings_manager.default_projects_directory()),
        ui_preferences=preferences,
        recent_projects=settings_manager.load_recent_projects(),
    )
    window.ui_preferences_changed.connect(settings_manager.save_ui_preferences)
    window.recent_projects_changed.connect(settings_manager.save_recent_projects)
    window.setWindowIcon(application_icon)
    _loading_step(loading, "load", "done")
    _loading_step(loading, "open", "running")
    window.showMaximized()
    if loading is not None:
        loading.set_step("open", "done")
        loading.finish(window)
    # Looks for a usable GPU in a separate short-lived process; the window does not wait for it.
    window.start_hardware_probe()
    window.enable_cameras()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
