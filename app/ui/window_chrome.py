"""Keep native Windows title bars in step with the application color theme."""

from __future__ import annotations

import sys

from PySide6.QtCore import QEvent, QObject
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QWidget

THEME_PROPERTY = "ui_theme"

_DWMWA_USE_IMMERSIVE_DARK_MODE = 20
_DWMWA_USE_IMMERSIVE_DARK_MODE_BEFORE_20H1 = 19
_SWP_REFRESH_FRAME = 0x0001 | 0x0002 | 0x0004 | 0x0010 | 0x0020  # no size, move, z-order or activation; frame changed


def _native_frames_available() -> bool:
    return sys.platform == "win32" and QGuiApplication.platformName() == "windows"


def set_title_bar_theme(widget: QWidget, theme: str) -> None:
    """Paint the native title bar of ``widget`` dark or light. Does nothing off Windows."""
    if not _native_frames_available() or not widget.isWindow():
        return
    from ctypes import byref, c_int, c_void_p, sizeof, windll

    try:
        window_handle = c_void_p(int(widget.winId()))
        value = c_int(1 if theme == "dark" else 0)
        for attribute in (_DWMWA_USE_IMMERSIVE_DARK_MODE, _DWMWA_USE_IMMERSIVE_DARK_MODE_BEFORE_20H1):
            if windll.dwmapi.DwmSetWindowAttribute(window_handle, attribute, byref(value), sizeof(value)) == 0:
                break
        windll.user32.SetWindowPos(window_handle, None, 0, 0, 0, 0, _SWP_REFRESH_FRAME)
    except (OSError, AttributeError, ValueError):
        return


class _TitleBarThemeFilter(QObject):
    """Theme every top-level window and dialog at the moment Qt shows it."""

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt naming
        if event.type() in {QEvent.Type.Show, QEvent.Type.WinIdChange} and isinstance(watched, QWidget):
            if watched.isWindow():
                application = QApplication.instance()
                theme = application.property(THEME_PROPERTY) if application is not None else None
                set_title_bar_theme(watched, str(theme or "dark"))
        return False


def install_title_bar_theming(application: QApplication) -> None:
    """Follow the application's ``ui_theme`` property on every window shown from now on."""
    if not _native_frames_available():
        return
    application.installEventFilter(_TitleBarThemeFilter(application))


def refresh_title_bars(application: QApplication, theme: str) -> None:
    """Re-theme the title bars of windows that are already open."""
    for widget in application.topLevelWidgets():
        if widget.isVisible():
            set_title_bar_theme(widget, theme)
