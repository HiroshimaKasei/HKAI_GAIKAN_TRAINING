"""Application entrypoint tests."""

from __future__ import annotations

from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace


def test_application_entrypoint_starts_main_window_maximized(tmp_path: Path, monkeypatch) -> None:
    """The desktop shell should use the available display at launch."""
    import app.main as application_main

    saved_preferences = SimpleNamespace(language="ja", theme="light", advanced_mode=True)
    saved: list[object] = []
    preference_listeners: list[object] = []
    remembered_projects = ["C:/projects/A"]
    saved_projects: list[list[str]] = []
    project_listeners: list[object] = []
    applied_themes: list[tuple[object, str]] = []
    loading_events: list[tuple[object, ...]] = []

    class FakeLoadingPage:
        def set_step(self, step: str, state: str, detail: str = "") -> None:
            loading_events.append((step, state, detail) if detail else (step, state))

        def translate(self, english: str) -> str:
            return f"<{english}>"

        def finish(self, window: object) -> None:
            loading_events.append(("finish", window))

    class FakeApplication:
        instance: "FakeApplication | None" = None

        @staticmethod
        def setOrganizationName(_name: str) -> None:
            pass

        @staticmethod
        def setApplicationName(_name: str) -> None:
            pass

        @staticmethod
        def setAttribute(_attribute: object) -> None:
            pass

        def __init__(self, _arguments: list[str]) -> None:
            type(self).instance = self

        def setWindowIcon(self, icon: object) -> None:
            self.icon = icon

        def setApplicationDisplayName(self, _name: str) -> None:
            pass

        def setStyle(self, _name: str) -> None:
            pass

        def setProperty(self, name: str, value: object) -> None:
            self.properties = {**getattr(self, "properties", {}), name: value}

        def exec(self) -> int:
            return 0

    class FakeSettingsManager:
        def app_data_directory(self) -> Path:
            return tmp_path / "app-data"

        def default_projects_directory(self) -> Path:
            return tmp_path / "projects"

        def load_ui_preferences(self) -> object:
            return saved_preferences

        def save_ui_preferences(self, preferences: object) -> None:
            saved.append(preferences)

        def load_recent_projects(self) -> list[str]:
            return list(remembered_projects)

        def save_recent_projects(self, project_paths: list[str]) -> None:
            saved_projects.append(list(project_paths))

    class FakeProjectManager:
        def __init__(self, projects_directory: Path) -> None:
            self.projects_directory = projects_directory

    class FakeWindow:
        instance: "FakeWindow | None" = None

        def __init__(
            self,
            *,
            settings_manager: FakeSettingsManager,
            project_manager: FakeProjectManager,
            ui_preferences: object,
            recent_projects: list[str],
        ) -> None:
            self.settings_manager = settings_manager
            self.project_manager = project_manager
            self.ui_preferences = ui_preferences
            self.recent_projects = recent_projects
            self.ui_preferences_changed = SimpleNamespace(connect=preference_listeners.append)
            self.recent_projects_changed = SimpleNamespace(connect=project_listeners.append)
            self.maximized = False
            self.hardware_probe_started_after_show = False
            type(self).instance = self

        def showMaximized(self) -> None:
            self.maximized = True

        def start_hardware_probe(self) -> None:
            self.hardware_probe_started_after_show = self.maximized

        def enable_cameras(self) -> None:
            self.cameras_enabled = True

        def setWindowIcon(self, icon: object) -> None:
            self.icon = icon

    core_module = ModuleType("PySide6.QtCore")
    core_module.QSettings = SimpleNamespace(
        Format=SimpleNamespace(IniFormat=object()),
        setDefaultFormat=lambda _format: None,
    )
    core_module.Qt = SimpleNamespace(ApplicationAttribute=SimpleNamespace(AA_DontUseNativeDialogs=object()))
    gui_module = ModuleType("PySide6.QtGui")
    gui_module.QIcon = lambda path: path
    widgets_module = ModuleType("PySide6.QtWidgets")
    widgets_module.QApplication = FakeApplication
    main_window_module = ModuleType("app.ui.main_window")
    main_window_module.MainWindow = FakeWindow
    styles_module = ModuleType("app.ui.styles")
    styles_module.apply_theme = lambda application, theme: applied_themes.append((application, theme))
    monkeypatch.setitem(sys.modules, "PySide6.QtCore", core_module)
    monkeypatch.setitem(sys.modules, "PySide6.QtGui", gui_module)
    monkeypatch.setitem(sys.modules, "PySide6.QtWidgets", widgets_module)
    monkeypatch.setitem(sys.modules, "app.ui.main_window", main_window_module)
    monkeypatch.setitem(sys.modules, "app.ui.styles", styles_module)
    monkeypatch.setattr(application_main, "configure_logging", lambda: None)
    monkeypatch.setattr(application_main, "_install_title_bar_theming", lambda _application: None)
    monkeypatch.setattr(application_main, "_show_loading_page", lambda _preferences: FakeLoadingPage())
    monkeypatch.setattr(application_main, "SettingsManager", FakeSettingsManager)
    monkeypatch.setattr(application_main, "_create_project_manager", FakeProjectManager)

    assert application_main.main() == 0
    assert FakeWindow.instance is not None
    assert FakeWindow.instance.maximized
    assert str(FakeApplication.instance.icon).endswith("app\\ui\\assets\\aigaikan_training.ico")
    assert FakeWindow.instance.icon == FakeApplication.instance.icon
    # The saved language, theme and mode are restored, and later changes are written back.
    assert FakeWindow.instance.ui_preferences is saved_preferences
    assert applied_themes == [(FakeApplication.instance, "light")]
    assert FakeApplication.instance.properties == {"ui_theme": "light"}
    assert len(preference_listeners) == 1
    preference_listeners[0]("changed")
    assert saved == ["changed"]
    # Remembered projects are restored the same way, and the hardware check starts once the window is up.
    assert FakeWindow.instance.recent_projects == remembered_projects
    assert len(project_listeners) == 1
    project_listeners[0](["C:/projects/B"])
    assert saved_projects == [["C:/projects/B"]]
    assert FakeWindow.instance.hardware_probe_started_after_show
    # Only the real program may look for cameras.
    assert FakeWindow.instance.cameras_enabled
    # The loading page follows the start-up and is closed once the window is on screen.
    assert loading_events == [
        # The step says what it is doing, in the page's language, so it never looks stuck.
        ("load", "running", "<Loading the AI libraries...>"),
        ("load", "running", "<Preparing the screen...>"),
        ("load", "done"),
        ("open", "running"),
        ("open", "done"),
        ("finish", FakeWindow.instance),
    ]
