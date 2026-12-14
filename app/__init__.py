"""Anomalib Trainer application package."""

from .runtime_libraries import preload_cpp_runtime
from .version import APP_NAME, APP_VERSION

# Must run before PySide6 or PyTorch is imported anywhere in this process.
preload_cpp_runtime()

__all__ = ["APP_NAME", "APP_VERSION"]
