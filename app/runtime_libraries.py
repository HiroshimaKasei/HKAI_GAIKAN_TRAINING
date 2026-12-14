"""Load the newest Visual C++ runtime before Qt can load its older bundled copy.

PySide6 6.7 ships ``msvcp140.dll`` 14.29 in its own folder.  Windows keeps one
module per DLL name in a process, so when Qt is imported before PyTorch,
PyTorch 2.10 and later receive that old copy and ``c10.dll`` fails to
initialise with ``WinError 1114``.  Loading the newest installed copy first
makes the import order irrelevant; newer runtimes stay compatible with Qt.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

CPP_RUNTIME_LIBRARIES = (
    "msvcp140.dll",
    "msvcp140_1.dll",
    "msvcp140_2.dll",
    "msvcp140_atomic_wait.dll",
    "msvcp140_codecvt_ids.dll",
)


def _file_version(path: Path) -> tuple[int, int, int, int]:
    """Return the four-part Windows file version of ``path``, or zeros when it has none."""
    import ctypes
    from ctypes import wintypes

    version_api = ctypes.WinDLL("version.dll")
    size = version_api.GetFileVersionInfoSizeW(str(path), None)
    if not size:
        return (0, 0, 0, 0)
    buffer = ctypes.create_string_buffer(size)
    if not version_api.GetFileVersionInfoW(str(path), 0, size, buffer):
        return (0, 0, 0, 0)
    value = ctypes.c_void_p()
    length = wintypes.UINT()
    if not version_api.VerQueryValueW(buffer, "\\", ctypes.byref(value), ctypes.byref(length)) or not value.value:
        return (0, 0, 0, 0)
    # VS_FIXEDFILEINFO: signature, structure version, file version (high word pair, low word pair).
    fields = ctypes.cast(value, ctypes.POINTER(wintypes.DWORD * 4)).contents
    return (fields[2] >> 16, fields[2] & 0xFFFF, fields[3] >> 16, fields[3] & 0xFFFF)


def runtime_directories() -> list[Path]:
    """Return the places a current Visual C++ runtime is normally installed."""
    system_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    directories = [Path(sys.base_prefix), Path(sys.prefix), system_root / "System32"]
    return list(dict.fromkeys(directories))


def preload_cpp_runtime() -> Path | None:
    """Load the newest Visual C++ runtime and return the folder it came from."""
    if sys.platform != "win32":
        return None
    import ctypes

    try:
        candidates = [
            directory for directory in runtime_directories() if (directory / CPP_RUNTIME_LIBRARIES[0]).is_file()
        ]
        if not candidates:
            return None
        newest = max(candidates, key=lambda directory: _file_version(directory / CPP_RUNTIME_LIBRARIES[0]))
        for name in CPP_RUNTIME_LIBRARIES:
            library = newest / name
            if library.is_file():
                ctypes.WinDLL(str(library))
        return newest
    except OSError:
        # Never block start-up here: a genuinely missing runtime is reported by the dependency check.
        return None
