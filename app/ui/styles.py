"""Application styles for the dark and light themes.

The dark sheet is the source of truth.  The light sheet is derived from it by
mapping every dark colour to its light counterpart, so a rule added once is
themed in both.  ``build_style`` raises when a colour has no light mapping.
"""

from __future__ import annotations

import re

DARK_THEME = "dark"
LIGHT_THEME = "light"
THEMES = (DARK_THEME, LIGHT_THEME)

_BASE_STYLE = """
QMainWindow, QWidget#AppShell {
    background: #0d1012;
    color: #e7eff0;
    font-family: "Bahnschrift", "Segoe UI", "Noto Sans JP", "Meiryo", sans-serif;
    font-size: 13px;
}
QWidget#AppHeader {
    background: #151b1e;
    border-bottom: 1px solid #2c3d40;
}
QLabel#BrandLogo {
    background: transparent;
    border: none;
}
QLabel#BrandTitle {
    color: #f1f7f7;
    font-size: 20px;
    font-weight: 700;
}
QLabel#WorkspaceTitle {
    color: #87a0a2;
    font-size: 13px;
    font-weight: 600;
}
QLabel#ProjectIndicator {
    background: #1a292b;
    border: 1px solid #38565a;
    border-radius: 5px;
    color: #80f2e2;
    font-weight: 700;
    padding: 7px 12px;
}
QListWidget#Navigation {
    background: #101518;
    border: none;
    color: #a6babd;
    outline: 0;
    padding: 12px 10px;
}
QListWidget#Navigation::item {
    border-left: 3px solid transparent;
    border-radius: 4px;
    margin: 3px 0;
    padding: 11px 12px;
}
QListWidget#Navigation::item:hover {
    background: #1e4b50;
    color: #f2fffe;
}
QListWidget#Navigation::item:selected {
    background: #153438;
    border-left-color: #35ddcf;
    color: #dcfffb;
    font-weight: 700;
}
QStackedWidget {
    background: #0d1012;
}
QScrollArea#PageScrollArea {
    border: none;
}
QScrollArea#PageScrollArea::viewport, QWidget#WorkspacePage {
    background: #0d1012;
}
QScrollArea#PreprocessSettingsScrollArea {
    border: none;
    border-top: 1px solid #2c3d40;
}
QScrollArea#PreprocessSettingsScrollArea::viewport,
QScrollArea#PreprocessSettingsScrollArea::corner,
QWidget#PreprocessPreviewWorkspace,
QWidget#PreprocessSettingsContent {
    background: #0d1012;
}
QSplitter::handle {
    background: #223236;
    width: 1px;
}
QGroupBox {
    background: #151b1e;
    border: 1px solid #2c3d40;
    border-radius: 5px;
    color: #e7eff0;
    font-size: 13px;
    font-weight: 700;
    margin-top: 13px;
    padding: 14px 12px 10px 12px;
}
QGroupBox::title {
    background: #151b1e;
    color: #80f2e2;
    left: 13px;
    padding: 0 5px;
    subcontrol-origin: margin;
}
QLabel {
    color: #e7eff0;
}
QLabel#ModelSupport {
    background: #10272a;
    border-left: 3px solid #32d6c7;
    color: #b7eeea;
    padding: 7px 9px;
}
QLabel#DatasetThumbnail {
    background: #050708;
    border: 1px dashed #405a5e;
    color: #829396;
    padding: 4px;
}
QLabel#MaskFormat {
    background: #403720;
    border-left: 3px solid #ffcf70;
    color: #ffdc9a;
    padding: 7px 9px;
}
QDialog, QMessageBox, QMenu {
    background: #151b1e;
    border: 1px solid #38565a;
    color: #e7eff0;
}
QDialog QLabel, QMessageBox QLabel, QMenu::item {
    background: transparent;
    color: #e7eff0;
}
QDialogButtonBox {
    background: #151b1e;
}
QFileDialog QListView, QFileDialog QTreeView, QFileDialog QSidebar {
    background: #101518;
    border: 1px solid #38565a;
    color: #e7eff0;
    selection-background-color: #153438;
    selection-color: #dcfffb;
}
QToolTip {
    background: #151b1e;
    border: 1px solid #38565a;
    color: #e7eff0;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit, QPlainTextEdit {
    background: #101518;
    border: 1px solid #38565a;
    border-radius: 4px;
    color: #e7eff0;
    min-height: 30px;
    padding: 3px 8px;
    selection-background-color: #1e7775;
    selection-color: #ffffff;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QTextEdit:focus, QPlainTextEdit:focus {
    border: 2px solid #35ddcf;
}
QSpinBox:disabled, QDoubleSpinBox:disabled {
    background: #151a1c;
    border-color: #293437;
    color: #718083;
}
QComboBox::drop-down {
    border: 0;
    width: 28px;
}
QComboBox QAbstractItemView {
    background: #151b1e;
    border: 1px solid #38565a;
    color: #e7eff0;
    selection-background-color: #153438;
    selection-color: #dcfffb;
}
QPushButton {
    background: #1a292b;
    border: 1px solid #38565a;
    border-radius: 5px;
    color: #d0e0e1;
    font-weight: 600;
    min-height: 32px;
    padding: 4px 13px;
}
QPushButton:hover {
    background: #263b3f;
    border-color: #78eadc;
    color: #f2fffe;
}
QPushButton:pressed {
    background: #10272a;
}
QPushButton:disabled {
    background: #151a1c;
    border-color: #293437;
    color: #62767a;
}
QPushButton#PrimaryButton {
    background: #153438;
    border-color: #35ddcf;
    color: #dcfffb;
}
QPushButton#PrimaryButton:hover {
    background: #1e4b50;
    border-color: #78eadc;
    color: #f2fffe;
}
QPushButton#PrimaryButton:disabled {
    background: #151a1c;
    border-color: #293437;
    color: #62767a;
}
QPushButton#AlertButton {
    background: #28191b;
    border-color: #753f42;
    color: #ffb1ad;
}
QPushButton#AlertButton:hover {
    background: #452124;
    border-color: #ff716b;
    color: #fff4f3;
}
QTableWidget {
    alternate-background-color: #101518;
    background: #151b1e;
    border: 1px solid #2c3d40;
    border-radius: 4px;
    color: #e7eff0;
    gridline-color: #223236;
    selection-background-color: #153438;
    selection-color: #dcfffb;
}
QHeaderView::section {
    background: #1a292b;
    border: none;
    border-bottom: 1px solid #38565a;
    color: #b7d4d5;
    font-weight: 700;
    padding: 7px;
}
QTabWidget::pane {
    border: 1px solid #38565a;
    background: #101518;
}
QTabBar::tab {
    background: #1a292b;
    color: #b7d4d5;
    border: 1px solid #38565a;
    padding: 10px 16px;
}
QTabBar::tab:selected {
    background: #153438;
    color: #dcfffb;
    border-bottom: 2px solid #32d6c7;
}
QTabBar::tab:hover {
    background: #243e41;
}
QProgressBar {
    background: #101518;
    border: 1px solid #38565a;
    border-radius: 4px;
    color: #e7eff0;
    min-height: 18px;
    text-align: center;
}
QProgressBar::chunk {
    background: #32d6c7;
    border-radius: 3px;
}
QCheckBox {
    color: #e7eff0;
    spacing: 7px;
}
QRadioButton {
    color: #e7eff0;
    spacing: 7px;
}
QCheckBox::indicator {
    background: #101518;
    border: 1px solid #405a5e;
    border-radius: 3px;
    height: 16px;
    width: 16px;
}
QCheckBox::indicator:checked {
    background: #32d6c7;
    border-color: #32d6c7;
}
QRadioButton::indicator {
    background: #101518;
    border: 1px solid #405a5e;
    border-radius: 8px;
    height: 16px;
    width: 16px;
}
QRadioButton::indicator:checked {
    background: #32d6c7;
    border-color: #32d6c7;
}
QScrollBar:vertical {
    background: transparent;
    margin: 2px;
    width: 10px;
}
QScrollBar::handle:vertical {
    background: #405a5e;
    border-radius: 4px;
    min-height: 24px;
}
"""

_EXTENSION_STYLE = """
QScrollBar:horizontal {
    background: transparent;
    height: 10px;
    margin: 2px;
}
QScrollBar::handle:horizontal {
    background: #405a5e;
    border-radius: 4px;
    min-width: 24px;
}
QScrollBar::add-line, QScrollBar::sub-line {
    height: 0;
    width: 0;
}
QPushButton#HeaderToggle {
    background: #101518;
    border: 1px solid #38565a;
    border-radius: 0;
    color: #a6babd;
    font-weight: 600;
    min-height: 26px;
    min-width: 54px;
    padding: 3px 12px;
}
QPushButton#HeaderToggle[segment="first"] {
    border-top-left-radius: 5px;
    border-bottom-left-radius: 5px;
}
QPushButton#HeaderToggle[segment="last"] {
    border-left: none;
    border-top-right-radius: 5px;
    border-bottom-right-radius: 5px;
}
QPushButton#HeaderToggle:hover {
    background: #263b3f;
    color: #f2fffe;
}
QPushButton#HeaderToggle:checked {
    background: #153438;
    border-color: #35ddcf;
    color: #dcfffb;
    font-weight: 700;
}
QLabel#QuickTitle {
    color: #f1f7f7;
    font-size: 22px;
    font-weight: 700;
}
QLabel#QuickSubtitle {
    color: #87a0a2;
    font-size: 14px;
}
QFrame#QuickStepCard {
    background: #151b1e;
    border: 1px solid #2c3d40;
    border-radius: 6px;
}
QLabel#StepBadge {
    background: #153438;
    border: 1px solid #35ddcf;
    border-radius: 15px;
    color: #dcfffb;
    font-size: 15px;
    font-weight: 700;
}
QLabel#QuickStepTitle {
    color: #f1f7f7;
    font-size: 16px;
    font-weight: 700;
}
QLabel#QuickHint {
    color: #87a0a2;
}
QLabel#QuickPath {
    background: #101518;
    border: 1px solid #2c3d40;
    border-radius: 4px;
    color: #d0e0e1;
    min-height: 30px;
    padding: 3px 8px;
}
QLabel#QuickCount {
    color: #80f2e2;
    font-weight: 700;
}
QRadioButton#PresetOption {
    font-size: 14px;
    font-weight: 700;
}
QPushButton#StartButton {
    background: #153438;
    border: 2px solid #35ddcf;
    border-radius: 6px;
    color: #dcfffb;
    font-size: 17px;
    font-weight: 700;
    min-height: 50px;
    padding: 6px 28px;
}
QPushButton#StartButton:hover {
    background: #1e4b50;
    border-color: #78eadc;
    color: #f2fffe;
}
QPushButton#StartButton:disabled {
    background: #151a1c;
    border-color: #293437;
    color: #62767a;
}
QLabel#QuickStatus, QLabel#ResultSummary {
    background: #10272a;
    border-left: 3px solid #32d6c7;
    color: #b7eeea;
    font-size: 14px;
    padding: 9px 11px;
}
QLabel#QuickStatus[state="warning"], QLabel#ResultSummary[state="warning"] {
    background: #403720;
    border-left-color: #ffcf70;
    color: #ffdc9a;
}
QLabel#QuickStatus[state="error"], QLabel#ResultSummary[state="error"], QLabel#NoNgWarning {
    background: #28191b;
    border-left: 3px solid #ff716b;
    color: #ffb1ad;
    padding: 9px 11px;
}
QPushButton#HeaderIconButton {
    background: #101518;
    border: 1px solid #38565a;
    border-radius: 5px;
    min-height: 26px;
    min-width: 22px;
    padding: 3px 8px;
}
QPushButton#HeaderIconButton:hover {
    background: #263b3f;
    border-color: #35ddcf;
}
QLabel#ProjectName {
    color: #f1f7f7;
    font-size: 20px;
    font-weight: 700;
}
QLabel#StatusBadge {
    background: #1a292b;
    border: 1px solid #38565a;
    border-radius: 9px;
    color: #a6babd;
    font-weight: 700;
    min-height: 18px;
    padding: 1px 10px;
}
QLabel#StatusBadge[state="ok"] {
    background: #153438;
    border-color: #35ddcf;
    color: #dcfffb;
}
QLabel#StatusBadge[state="warning"] {
    background: #403720;
    border-color: #ffcf70;
    color: #ffdc9a;
}
QLabel#StatusBadge[state="error"] {
    background: #28191b;
    border-color: #ff716b;
    color: #ffb1ad;
}
QLabel#StatusBadge[state="current"] {
    background: transparent;
    border-color: #35ddcf;
    color: #80f2e2;
}
QListWidget#RecentProjectsList {
    background: transparent;
    border: none;
    outline: none;
    padding: 0;
}
QListWidget#RecentProjectsList::item {
    background: transparent;
    border: none;
    padding: 0;
}
QListWidget#RecentProjectsList::item:selected, QListWidget#RecentProjectsList::item:hover {
    background: transparent;
    border: none;
}
QFrame#ProjectRow {
    background: #151b1e;
    border: 1px solid #2c3d40;
    border-radius: 6px;
}
QFrame#ProjectRow[current="true"] {
    background: #10272a;
    border: 1px solid #35ddcf;
}
QLabel#ProjectRowName {
    color: #f1f7f7;
    font-size: 15px;
    font-weight: 700;
}
QLabel#ProjectRowPath {
    color: #87a0a2;
    font-size: 12px;
}
QLabel#HardwareStatus {
    color: #b7eeea;
}
QLabel#HardwareStatus[state="warning"] {
    color: #ffdc9a;
}
QLabel#HardwareStatus[state="error"] {
    color: #ffb1ad;
}
QLabel#ChartSwatch {
    border-radius: 3px;
}
QLabel#ChartSwatch[series="good"] {
    background: #1fa99d;
}
QLabel#ChartSwatch[series="ng"] {
    background: #e5534b;
}
QFrame#OutcomeTile {
    background: #101518;
    border: 1px solid #2c3d40;
    border-radius: 8px;
}
QFrame#OutcomeTile[state="error"] {
    background: #28191b;
    border: 1px solid #753f42;
}
QLabel#OutcomeValue {
    color: #f1f7f7;
    font-size: 24px;
    font-weight: 700;
}
QLabel#OutcomeCaption {
    color: #a6babd;
    font-size: 12px;
}
QLabel#OutcomeSymbol {
    font-size: 16px;
    font-weight: 700;
}
QLabel#OutcomeSymbol[kind="ok"] {
    color: #35ddcf;
}
QLabel#OutcomeSymbol[kind="error"] {
    color: #ff716b;
}
QWidget#LoadingPage {
    background: #0d1012;
    border: 1px solid #38565a;
}
QLabel#LoadingTitle {
    color: #f1f7f7;
    font-size: 34px;
    font-weight: 700;
}
QLabel#LoadingSubtitle {
    color: #87a0a2;
    font-size: 15px;
}
QFrame#LoadingCard {
    background: #151b1e;
    border: 1px solid #2c3d40;
    border-radius: 10px;
}
QFrame#LoadingDivider {
    background: #223236;
    border: none;
    max-height: 1px;
    min-height: 1px;
}
QLabel#LoadingStepName {
    color: #e7eff0;
    font-size: 15px;
    font-weight: 600;
}
QLabel#LoadingStepName[state="pending"], QLabel#LoadingStepName[state="skipped"] {
    color: #87a0a2;
}
QLabel#LoadingStepDetail {
    color: #87a0a2;
    font-size: 13px;
}
QLabel#LoadingStepDetail[state="running"] {
    color: #80f2e2;
}
QLabel#LoadingStepDetail[state="warning"] {
    color: #ffdc9a;
}
QLabel#LoadingStepDetail[state="failed"] {
    color: #ffb1ad;
}
QLabel#LoadingHint {
    background: #10272a;
    border-radius: 8px;
    color: #b7eeea;
    font-size: 13px;
    padding: 9px 14px;
}
QLabel#LoadingElapsed {
    color: #87a0a2;
    font-size: 13px;
}
QLabel#LoadingError {
    background: #28191b;
    border: 1px solid #753f42;
    border-radius: 8px;
    color: #ffb1ad;
    font-size: 13px;
    padding: 10px 14px;
}
"""

_LIGHT_ONLY_STYLE = """
QPushButton#PrimaryButton, QPushButton#StartButton {
    background: #0c8f86;
    border-color: #0a7f77;
    color: #ffffff;
}
QPushButton#PrimaryButton:hover, QPushButton#StartButton:hover {
    background: #0a7f77;
    border-color: #086860;
    color: #ffffff;
}
QPushButton#PrimaryButton:disabled, QPushButton#StartButton:disabled {
    background: #eceff0;
    border-color: #d5dcde;
    color: #9aa8ab;
}
"""

# Every colour of the dark sheet and its counterpart in the light sheet.
_LIGHT_BY_DARK = {
    "#050708": "#e3e9eb",  # image placeholder background
    "#0d1012": "#eef2f3",  # window background
    "#101518": "#fafcfc",  # navigation, inputs, lists
    "#10272a": "#e2f5f3",  # information background, pressed button
    "#151a1c": "#eceff0",  # disabled background
    "#151b1e": "#ffffff",  # header, group boxes, dialogs, tables
    "#153438": "#d6f3f0",  # selection and primary background
    "#1a292b": "#eef3f4",  # buttons, table headers, tabs
    "#1e4b50": "#bfeae5",  # hover on an accent surface
    "#1e7775": "#0c8f86",  # text selection background
    "#1fa99d": "#0c8f86",  # chart series: good images
    "#223236": "#dfe6e8",  # dividers and grid lines
    "#243e41": "#e3ecee",  # tab hover
    "#263b3f": "#e3ecee",  # button hover
    "#28191b": "#fdecea",  # alert background
    "#293437": "#d5dcde",  # disabled border
    "#2c3d40": "#d3dcde",  # subtle border
    "#32d6c7": "#0fa397",  # accent fill
    "#35ddcf": "#0c8f86",  # accent line and focus ring
    "#38565a": "#a9bbbe",  # control border
    "#403720": "#fff4d6",  # warning background
    "#405a5e": "#9db0b3",  # checkbox border, scrollbar handle
    "#452124": "#f9d6d2",  # alert hover background
    "#62767a": "#9aa8ab",  # disabled button text
    "#718083": "#9aa8ab",  # disabled input text
    "#753f42": "#e0a09c",  # alert border
    "#78eadc": "#0a7f77",  # accent hover border
    "#80f2e2": "#0a6f68",  # accent text
    "#829396": "#6f8386",  # placeholder text
    "#87a0a2": "#5d7275",  # muted text
    "#a6babd": "#3f5356",  # navigation text
    "#b7d4d5": "#2f4a4d",  # table header and tab text
    "#b7eeea": "#0b5d57",  # information text
    "#d0e0e1": "#2c3b3e",  # secondary text
    "#dcfffb": "#064f4a",  # text on an accent surface
    "#e5534b": "#c9372c",  # chart series: defect images
    "#e7eff0": "#1b2629",  # primary text
    "#f1f7f7": "#0f1a1c",  # strong text
    "#f2fffe": "#043c38",  # hover text on an accent surface
    "#ff716b": "#c9372c",  # alert accent
    "#ffb1ad": "#a3271f",  # alert text
    "#ffcf70": "#d99a00",  # warning accent
    "#ffdc9a": "#7a5600",  # warning text
    "#fff4f3": "#7d1a14",  # alert hover text
    "#ffffff": "#ffffff",  # text on a text selection
}

_COLOR_PATTERN = re.compile(r"#[0-9a-fA-F]{6}")

_DARK_STYLE = _BASE_STYLE + _EXTENSION_STYLE
APP_STYLE = _DARK_STYLE


def normalize_theme(theme: str | None) -> str:
    """Return a supported theme name, falling back to the dark theme."""
    return theme if theme in THEMES else DARK_THEME


def build_style(theme: str = DARK_THEME) -> str:
    """Return the application style sheet for ``theme``."""
    if normalize_theme(theme) == DARK_THEME:
        return _DARK_STYLE
    themed = _COLOR_PATTERN.sub(lambda match: _LIGHT_BY_DARK[match.group(0).lower()], _DARK_STYLE)
    return themed + _LIGHT_ONLY_STYLE


def theme_colors(theme: str = DARK_THEME) -> dict[str, str]:
    """Return the few colours that code outside the style sheet needs."""
    dark = {
        "window": "#0d1012",
        "surface": "#151b1e",
        "input": "#101518",
        "text": "#e7eff0",
        "muted_text": "#87a0a2",
        "disabled_text": "#62767a",
        "button": "#1a292b",
        "accent": "#35ddcf",
        "selection": "#1e7775",
        "selection_text": "#ffffff",
        "border": "#38565a",
        "strong_text": "#f1f7f7",
        "subtle_border": "#2c3d40",
        "grid": "#223236",
        "ok": "#35ddcf",
        "warning": "#ffcf70",
        "error": "#ff716b",
        "placeholder": "#050708",
        "series_good": "#1fa99d",
        "series_ng": "#e5534b",
    }
    if normalize_theme(theme) == DARK_THEME:
        return dark
    return {name: _LIGHT_BY_DARK[color] for name, color in dark.items()}


def build_palette(theme: str = DARK_THEME):
    """Return a Qt palette so widgets the style sheet does not reach still match the theme."""
    from PySide6.QtGui import QColor, QPalette

    colors = theme_colors(theme)
    palette = QPalette()
    roles = {
        QPalette.ColorRole.Window: "window",
        QPalette.ColorRole.WindowText: "text",
        QPalette.ColorRole.Base: "input",
        QPalette.ColorRole.AlternateBase: "surface",
        QPalette.ColorRole.Text: "text",
        QPalette.ColorRole.Button: "button",
        QPalette.ColorRole.ButtonText: "text",
        QPalette.ColorRole.ToolTipBase: "surface",
        QPalette.ColorRole.ToolTipText: "text",
        QPalette.ColorRole.PlaceholderText: "muted_text",
        QPalette.ColorRole.Highlight: "selection",
        QPalette.ColorRole.HighlightedText: "selection_text",
        QPalette.ColorRole.Link: "accent",
        QPalette.ColorRole.Mid: "border",
    }
    for role, name in roles.items():
        palette.setColor(role, QColor(colors[name]))
    for role in (QPalette.ColorRole.WindowText, QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(colors["disabled_text"]))
    return palette


def apply_theme(application, theme: str = DARK_THEME) -> str:
    """Apply ``theme`` to the whole application and return the theme actually used."""
    resolved = normalize_theme(theme)
    application.setPalette(build_palette(resolved))
    application.setStyleSheet(build_style(resolved))
    return resolved
