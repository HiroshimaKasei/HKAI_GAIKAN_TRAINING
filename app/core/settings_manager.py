"""Application settings management."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import logging
import os
from pathlib import Path

LOGGER = logging.getLogger(__name__)

SUPPORTED_LANGUAGES = ("en", "ja")
SUPPORTED_THEMES = ("dark", "light")


@dataclass(frozen=True, slots=True)
class UiPreferences:
    """Display choices that belong to the operator, not to a project."""

    language: str = "en"
    theme: str = "dark"
    advanced_mode: bool = False

    @classmethod
    def from_dict(cls, payload: object) -> "UiPreferences":
        """Read saved preferences, replacing anything unknown with its default."""
        if not isinstance(payload, dict):
            return cls()
        language = payload.get("language")
        theme = payload.get("theme")
        return cls(
            language=language if language in SUPPORTED_LANGUAGES else "en",
            theme=theme if theme in SUPPORTED_THEMES else "dark",
            advanced_mode=payload.get("advanced_mode") is True,
        )


class SettingsManager:
    """Small wrapper around QSettings-like behavior for defaults."""

    ORGANIZATION = "AnomalibTrainer"
    APPLICATION = "AnomalibTrainer"
    UI_PREFERENCES_FILE_NAME = "ui_preferences.json"
    RECENT_PROJECTS_FILE_NAME = "recent_projects.json"

    def app_data_directory(self) -> Path:
        """Return the per-user application data directory."""
        local = os.environ.get("LOCALAPPDATA")
        if local:
            return Path(local) / self.APPLICATION
        return Path.home() / ".anomalib_trainer"

    def default_projects_directory(self) -> Path:
        """Return the default projects directory."""
        documents = Path.home() / "Documents"
        return documents / "AnomalibProjects"

    def recent_projects_path(self) -> Path:
        """Return the file that remembers which projects were opened on this PC."""
        return self.app_data_directory() / self.RECENT_PROJECTS_FILE_NAME

    def load_recent_projects(self) -> list[str]:
        """Return remembered project folders, newest first; unreadable data gives an empty list."""
        try:
            payload = json.loads(self.recent_projects_path().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        if not isinstance(payload, list):
            return []
        return [item for item in payload if isinstance(item, str) and item]

    def save_recent_projects(self, project_paths: list[str]) -> None:
        """Persist remembered project folders; a failed write never interrupts the operator."""
        path = self.recent_projects_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(list(project_paths), indent=2), encoding="utf-8")
            temporary.replace(path)
        except OSError:
            LOGGER.warning("Could not save recent projects to %s", path, exc_info=True)

    def ui_preferences_path(self) -> Path:
        """Return the file that stores language, theme and workflow mode."""
        return self.app_data_directory() / self.UI_PREFERENCES_FILE_NAME

    def load_ui_preferences(self) -> UiPreferences:
        """Return saved display preferences, or the defaults when none are readable."""
        try:
            payload = json.loads(self.ui_preferences_path().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return UiPreferences()
        return UiPreferences.from_dict(payload)

    def save_ui_preferences(self, preferences: UiPreferences) -> None:
        """Persist display preferences; a failed write never interrupts the operator."""
        path = self.ui_preferences_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(asdict(preferences), indent=2), encoding="utf-8")
            temporary.replace(path)
        except OSError:
            LOGGER.warning("Could not save UI preferences to %s", path, exc_info=True)
