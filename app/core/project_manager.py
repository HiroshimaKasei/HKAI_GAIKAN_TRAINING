"""Project persistence and filesystem management."""

from __future__ import annotations

import json
import logging
import shutil
import hashlib
from uuid import uuid4
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Any

from app.core.inspection_region import read_inspection_region, write_inspection_region
from app.core.preprocessing_contract import read_preprocessing_config, write_preprocessing_config
from app.models.project_config import ProjectConfig

LOGGER = logging.getLogger(__name__)


class ProjectManager:
    """Manage project creation, loading, and persistence."""

    PROJECTS_ROOT_NAME = "AnomalibProjects"
    PROJECT_FILE_NAME = "project.json"
    INSPECTION_REGION_FILE_NAME = "inspection_region.json"
    PREPROCESSING_FILE_NAME = "preprocessing.json"
    REQUIRED_DIRECTORIES = (
        "dataset/ok_train",
        "dataset/ok_validation",
        "dataset/ng_validation",
        "dataset/ok_test",
        "dataset/ng_test",
        "dataset/masks",
        "runs",
        "exports",
        "logs",
    )

    def __init__(self, default_root: Path) -> None:
        self.default_root = default_root

    def create_project(self, project_name: str, parent_directory: Path | None = None) -> ProjectConfig:
        """Create a new project with the required folder structure."""
        project_name = project_name.strip()
        if not project_name or Path(project_name).name != project_name or project_name in {".", ".."}:
            raise ValueError("Project name must be a single folder name")
        root = (parent_directory or self.default_root).expanduser().resolve()
        project_root = root / project_name
        project_root.mkdir(parents=True, exist_ok=False)
        for relative in self.REQUIRED_DIRECTORIES:
            (project_root / relative).mkdir(parents=True, exist_ok=True)

        project = ProjectConfig(name=project_name, project_path=str(project_root))
        self.save_project(project)
        LOGGER.info("Created project '%s' at %s", project_name, project_root)
        return project

    def load_project(self, project_file_or_directory: Path) -> ProjectConfig:
        """Load a project from its directory or project file."""
        path = project_file_or_directory.expanduser().resolve()
        project_file = path if path.name == self.PROJECT_FILE_NAME else path / self.PROJECT_FILE_NAME
        payload = self._read_project_payload(project_file)
        project = ProjectConfig.from_dict(payload)
        inspection_region_path = project.root_path / self.INSPECTION_REGION_FILE_NAME
        if inspection_region_path.is_file():
            project.inspection_region = read_inspection_region(inspection_region_path)
        preprocessing_path = project.root_path / self.PREPROCESSING_FILE_NAME
        if preprocessing_path.is_file():
            project.preprocessing = read_preprocessing_config(preprocessing_path)
        project.mark_opened()
        self.save_project(project)
        LOGGER.info("Loaded project '%s' from %s", project.name, project_file)
        return project

    def save_project(self, project: ProjectConfig) -> Path:
        """Save project metadata using an atomic write."""
        project_root = Path(project.project_path).expanduser().resolve()
        project_root.mkdir(parents=True, exist_ok=True)
        project_file = project_root / self.PROJECT_FILE_NAME
        # Stage all three files before replacing any; restore earlier replacements on failure.
        with TemporaryDirectory(dir=project_root, prefix=".project-save-") as directory:
            stage = Path(directory)
            write_inspection_region(stage / self.INSPECTION_REGION_FILE_NAME, project.inspection_region)
            write_preprocessing_config(stage / self.PREPROCESSING_FILE_NAME, project.preprocessing)
            self._atomic_write_json(stage / self.PROJECT_FILE_NAME, project.to_dict())
            names = (self.INSPECTION_REGION_FILE_NAME, self.PREPROCESSING_FILE_NAME, self.PROJECT_FILE_NAME)
            originals = {name: (project_root / name).read_bytes() if (project_root / name).exists() else None for name in names}
            replaced = []
            try:
                for name in names:
                    (stage / name).replace(project_root / name)
                    replaced.append(name)
            except OSError:
                for name in reversed(replaced):
                    original = originals[name]
                    if original is None:
                        (project_root / name).unlink(missing_ok=True)
                    else:
                        recovery = project_root / f".{name}.recovery-{uuid4().hex}"
                        recovery.write_bytes(original)
                        recovery.replace(project_root / name)
                raise
        return project_file

    def create_run_directory(self, project: ProjectConfig, model_slug: str) -> Path:
        """Create a unique timestamped run directory."""
        runs_root = Path(project.project_path) / "runs"
        runs_root.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        base_name = f"{timestamp}_{model_slug.lower()}"
        candidate = runs_root / base_name
        counter = 1
        while candidate.exists():
            counter += 1
            candidate = runs_root / f"{base_name}_{counter}"
        candidate.mkdir(parents=True, exist_ok=False)
        return candidate

    def import_dataset_folder(self, source: Path, destination: Path, copy_files: bool,
                              cancelled: Callable[[], bool] = lambda: False,
                              progress: Callable[[int, int], None] = lambda current, total: None) -> Path:
        """Copy a dataset folder into the project or keep the original reference."""
        source = source.expanduser().resolve()
        destination = destination.expanduser().resolve()
        if not source.exists():
            raise FileNotFoundError(f"Dataset folder does not exist: {source}")
        if not source.is_dir():
            raise NotADirectoryError(f"Dataset path is not a folder: {source}")
        if not copy_files:
            return source
        dataset_root = destination.parent
        if source.is_relative_to(dataset_root):
            return source
        if destination.is_relative_to(source):
            raise ValueError("Cannot copy a folder into one of its own subfolders. Select the image folder instead.")

        from app.core.background_task import OperationCancelled
        destination.parent.mkdir(parents=True, exist_ok=True)
        total = sum(1 for item in source.rglob("*") if item.is_file())
        copied = 0
        def copy_checked(src, dst):
            nonlocal copied
            digest = hashlib.sha256()
            with open(src, "rb") as reader, open(dst, "wb") as writer:
                while chunk := reader.read(1024 * 1024):
                    if cancelled():
                        raise OperationCancelled("Dataset import cancelled")
                    digest.update(chunk)
                    writer.write(chunk)
            check = hashlib.sha256()
            with open(dst, "rb") as reader:
                while chunk := reader.read(1024 * 1024):
                    if cancelled():
                        raise OperationCancelled("Dataset import cancelled")
                    check.update(chunk)
            if digest.digest() != check.digest():
                raise OSError(f"Copied file verification failed: {src}")
            shutil.copystat(src, dst)
            copied += 1
            progress(copied, total)
            return str(dst)
        backup = destination.with_name(f".{destination.name}-backup-{uuid4().hex}")
        with TemporaryDirectory(dir=destination.parent, prefix=f".{destination.name}-import-") as temp_directory:
            staged_destination = Path(temp_directory) / "data"
            shutil.copytree(source, staged_destination, copy_function=copy_checked)
            if cancelled():
                raise OperationCancelled("Dataset import cancelled")
            had_destination = destination.exists()
            if had_destination:
                destination.replace(backup)
            try:
                staged_destination.replace(destination)
            except OSError:
                if had_destination:
                    # Backup is outside the temporary directory: preserve it if rollback is locked.
                    backup.replace(destination)
                raise
        if backup.exists():
            try:
                shutil.rmtree(backup)
            except OSError:
                LOGGER.warning("Import committed; previous dataset retained at %s", backup)
        return destination

    def _read_project_payload(self, project_file: Path) -> dict[str, Any]:
        try:
            return json.loads(project_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            backup_file = project_file.with_suffix(project_file.suffix + ".bak")
            shutil.copy2(project_file, backup_file)
            LOGGER.exception("Malformed project file backed up to %s", backup_file)
            raise

    def _atomic_write_json(self, path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(payload, indent=2, ensure_ascii=False)
        with NamedTemporaryFile("w", delete=False, dir=path.parent, encoding="utf-8") as handle:
            handle.write(text)
            temp_path = Path(handle.name)
        temp_path.replace(path)
