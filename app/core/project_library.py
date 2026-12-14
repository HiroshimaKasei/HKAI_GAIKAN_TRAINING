"""Read-only summaries of the projects on this PC for the Home page project list.

Nothing here opens or modifies a project: a summary is read straight from ``project.json`` so
listing projects never changes their "last opened" time or any other stored value.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
from typing import Iterable

from app.core.project_manager import ProjectManager
from app.models.dataset_config import DatasetRole
from app.models.project_config import ISO_FORMAT, ProjectConfig

MAXIMUM_LISTED_PROJECTS = 100
MAXIMUM_RECENT_PROJECTS = 30


@dataclass(frozen=True, slots=True)
class ProjectSummary:
    """What the project list shows for one project folder."""

    name: str
    path: str
    available: bool = True
    status: str = "Not trained"
    model_name: str = ""
    good_images: int = 0
    defect_images: int = 0
    created_at: str = ""
    last_opened_at: str = ""


def path_key(path: str | Path) -> str:
    """Return a comparison key that treats two spellings of one Windows path as equal."""
    return os.path.normcase(os.path.abspath(str(path)))


def format_timestamp(value: str) -> str:
    """Show a stored UTC timestamp as local ``YYYY-MM-DD HH:MM``; unknown formats are returned as they are."""
    if not value:
        return "-"
    try:
        moment = datetime.strptime(value, ISO_FORMAT)
    except ValueError:
        try:
            moment = datetime.fromisoformat(value)
        except ValueError:
            return value
    if moment.tzinfo is not None:
        moment = moment.astimezone()
    return moment.strftime("%Y-%m-%d %H:%M")


def summarize_project(project: ProjectConfig) -> ProjectSummary:
    """Summarize a project that is already loaded."""
    folders = project.dataset.folders
    return ProjectSummary(
        name=project.name,
        path=project.project_path,
        available=True,
        status=project.last_training_status,
        model_name=project.training.model_name,
        good_images=folders[DatasetRole.OK_TRAIN].image_count,
        defect_images=folders[DatasetRole.NG_TEST].image_count,
        created_at=project.created_at,
        last_opened_at=project.last_opened_at,
    )


def read_project_summary(project_directory: str | Path) -> ProjectSummary:
    """Summarize the project stored in ``project_directory`` without opening it."""
    directory = Path(project_directory)
    project_file = directory / ProjectManager.PROJECT_FILE_NAME
    try:
        payload = json.loads(project_file.read_text(encoding="utf-8"))
        project = ProjectConfig.from_dict(payload)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return ProjectSummary(name=directory.name or str(directory), path=str(directory), available=False)
    summary = summarize_project(project)
    # The folder on disk is the truth: a project copied elsewhere still records its old path.
    return ProjectSummary(
        name=summary.name,
        path=str(directory),
        available=True,
        status=summary.status,
        model_name=summary.model_name,
        good_images=summary.good_images,
        defect_images=summary.defect_images,
        created_at=summary.created_at,
        last_opened_at=summary.last_opened_at,
    )


def list_projects(projects_root: Path, recent_paths: Iterable[str] = ()) -> list[ProjectSummary]:
    """Return every project in ``projects_root`` plus the remembered ones stored elsewhere.

    Projects are ordered newest-opened first.  A remembered project whose folder is gone is kept,
    marked unavailable, so the operator can see that it moved and remove it from the list.
    """
    candidates: dict[str, Path] = {}
    for recent in recent_paths:
        if recent:
            candidates.setdefault(path_key(recent), Path(recent))
    try:
        children = sorted(projects_root.iterdir())
    except OSError:
        children = []
    for child in children:
        if len(candidates) >= MAXIMUM_LISTED_PROJECTS:
            break
        try:
            is_project = (child / ProjectManager.PROJECT_FILE_NAME).is_file()
        except OSError:
            is_project = False
        if is_project:
            candidates.setdefault(path_key(child), child)
    summaries = [read_project_summary(path) for path in candidates.values()]
    summaries.sort(key=lambda summary: (summary.available, summary.last_opened_at), reverse=True)
    return summaries


def remember_project(recent_paths: Iterable[str], project_path: str) -> list[str]:
    """Return ``recent_paths`` with ``project_path`` moved to the front, without duplicates."""
    key = path_key(project_path)
    remembered = [project_path]
    remembered.extend(path for path in recent_paths if path and path_key(path) != key)
    return remembered[:MAXIMUM_RECENT_PROJECTS]


def forget_project(recent_paths: Iterable[str], project_path: str) -> list[str]:
    """Return ``recent_paths`` without ``project_path``. The project folder itself is not touched."""
    key = path_key(project_path)
    return [path for path in recent_paths if path and path_key(path) != key]
