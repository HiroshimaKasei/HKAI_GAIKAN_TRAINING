"""Dataset import helpers."""

from __future__ import annotations

from pathlib import Path

from app.models.dataset_config import SUPPORTED_IMAGE_EXTENSIONS, DatasetConfig, DatasetRole, FolderImportMode


def count_supported_images(folder: Path, cancelled=lambda: False) -> int:
    """Count the images training would read from ``folder``, including its subfolders."""
    from app.core.background_task import OperationCancelled

    count = 0
    for path in folder.rglob("*"):
        if cancelled():
            raise OperationCancelled()
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
            count += 1
    return count


class DatasetManager:
    """Manage dataset folder selections."""

    def assign_folder(
        self,
        config: DatasetConfig,
        role: DatasetRole,
        path: Path,
        import_mode: FolderImportMode,
    ) -> None:
        """Assign a folder to a dataset role."""
        folder = config.folders[role]
        folder.path = str(path)
        folder.import_mode = import_mode

    def clear(self, config: DatasetConfig, role: DatasetRole | None = None) -> None:
        """Clear one or all dataset roles."""
        roles = [role] if role else list(config.folders)
        for current_role in roles:
            folder = config.folders[current_role]
            folder.path = ""
            folder.image_count = 0
            folder.invalid_image_count = 0
            folder.typical_resolution = ""
            folder.color_mode = ""
            folder.thumbnail_paths.clear()

