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
    applied_themes: list[tuple[object, str]] = []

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
        ) -> None:
            self.settings_manager = settings_manager
            self.project_manager = project_manager
            self.ui_preferences = ui_preferences
            self.ui_preferences_changed = SimpleNamespace(connect=preference_listeners.append)
            self.maximized = False
            type(self).instance = self

        def showMaximized(self) -> None:
            self.maximized = True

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
    monkeypatch.setattr(application_main, "SettingsManager", FakeSettingsManager)
    monkeypatch.setattr(application_main, "ProjectManager", FakeProjectManager)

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
