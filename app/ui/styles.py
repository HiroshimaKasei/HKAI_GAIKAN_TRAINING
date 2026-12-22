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
    background: #202020;
    color: #d9dcde;
    font-family: "Segoe UI Variable Text", "Segoe UI", "Yu Gothic UI", "Noto Sans JP", "Meiryo", sans-serif;
    font-size: 13px;
}
QWidget#AppHeader {
    background: #292929;
    border-bottom: 1px solid #404040;
}
QLabel#BrandLogo {
    background: transparent;
    border: none;
}
QLabel#BrandTitle {
    color: #f2f4f5;
    font-size: 20px;
    font-weight: 700;
}
QLabel#WorkspaceTitle {
    color: #9aa1a7;
    font-size: 13px;
    font-weight: 600;
}
QLabel#ProjectIndicator {
    background: #333333;
    border: 1px solid #555555;
    border-radius: 5px;
    color: #a9cfe0;
    font-weight: 700;
    padding: 7px 12px;
}
QListWidget#Navigation {
    background: #1b1b1b;
    border: none;
    color: #c4c8cc;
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
    background: #486c80;
    color: #f7fcfe;
}
QListWidget#Navigation::item:selected {
    background: #3a5a6c;
    border-left-color: #8fb7cc;
    color: #eef9fc;
    font-weight: 700;
}
QStackedWidget {
    background: #202020;
}
QScrollArea#PageScrollArea {
    border: none;
}
QScrollArea#PageScrollArea::viewport, QWidget#WorkspacePage {
    background: #202020;
}
QScrollArea#PreprocessSettingsScrollArea {
    border: none;
    border-top: 1px solid #404040;
}
QScrollArea#PreprocessSettingsScrollArea::viewport,
QScrollArea#PreprocessSettingsScrollArea::corner,
QWidget#PreprocessPreviewWorkspace,
QWidget#PreprocessSettingsContent {
    background: #202020;
}
QSplitter::handle {
    background: #363636;
    width: 1px;
}
QGroupBox {
    background: #292929;
    border: 1px solid #404040;
    border-radius: 8px;
    color: #d9dcde;
    font-size: 13px;
    font-weight: 700;
    margin-top: 13px;
    padding: 14px 12px 10px 12px;
}
QGroupBox::title {
    background: #292929;
    color: #a9cfe0;
    left: 13px;
    padding: 0 5px;
    subcontrol-origin: margin;
}
QLabel {
    color: #d9dcde;
}
QLabel#ModelSupport {
    background: #26353e;
    border-left: 3px solid #8eb4c9;
    color: #cfe3ec;
    padding: 7px 9px;
}
QLabel#DatasetThumbnail {
    background: #171717;
    border: 1px dashed #5e5e5e;
    color: #8a9096;
    padding: 4px;
}
QLabel#MaskFormat {
    background: #3d3523;
    border-left: 3px solid #d9b46c;
    color: #ecd9ae;
    padding: 7px 9px;
}
QDialog, QMessageBox, QMenu {
    background: #292929;
    border: 1px solid #555555;
    color: #d9dcde;
}
QDialog QLabel, QMessageBox QLabel, QMenu::item {
    background: transparent;
    color: #d9dcde;
}
QDialogButtonBox {
    background: #292929;
}
QFileDialog QListView, QFileDialog QTreeView, QFileDialog QSidebar {
    background: #1b1b1b;
    border: 1px solid #555555;
    color: #d9dcde;
    selection-background-color: #3a5a6c;
    selection-color: #eef9fc;
}
QToolTip {
    background: #292929;
    border: 1px solid #555555;
    color: #d9dcde;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit, QPlainTextEdit {
    background: #1b1b1b;
    border: 1px solid #555555;
    border-radius: 6px;
    color: #d9dcde;
    min-height: 30px;
    padding: 3px 8px;
    selection-background-color: #47748c;
    selection-color: #ffffff;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QTextEdit:focus, QPlainTextEdit:focus {
    border: 2px solid #8fb7cc;
}
QSpinBox:disabled, QDoubleSpinBox:disabled {
    background: #272727;
    border-color: #3a3a3a;
    color: #7d7d7d;
}
QComboBox::drop-down {
    border: 0;
    width: 28px;
}
QComboBox QAbstractItemView {
    background: #292929;
    border: 1px solid #555555;
    color: #d9dcde;
    selection-background-color: #3a5a6c;
    selection-color: #eef9fc;
}
QPushButton {
    background: #333333;
    border: 1px solid #555555;
    border-radius: 6px;
    color: #d2d6d9;
    font-weight: 600;
    min-height: 32px;
    padding: 4px 13px;
}
QPushButton:hover {
    background: #444444;
    border-color: #b4d3e2;
    color: #f7fcfe;
}
QPushButton:pressed {
    background: #26353e;
}
QPushButton:disabled {
    background: #272727;
    border-color: #3a3a3a;
    color: #777777;
}
QPushButton#PrimaryButton {
    background: #3a5a6c;
    border-color: #8fb7cc;
    color: #eef9fc;
}
QPushButton#PrimaryButton:hover {
    background: #486c80;
    border-color: #b4d3e2;
    color: #f7fcfe;
}
QPushButton#PrimaryButton:disabled {
    background: #272727;
    border-color: #3a3a3a;
    color: #777777;
}
QScrollArea#CameraSettingsScroll, QWidget#CameraSettingsPanel, QWidget#CameraSettingsArea, QWidget#CameraSettingsArea > QWidget#CameraSettingRow {
    background: transparent;
    border: none;
}
QPushButton#CaptureOkButton, QPushButton#CaptureNgButton {
    background: #1b423f;
    border: 2px solid #1fa99d;
    border-radius: 8px;
    color: #f2f4f5;
    font-size: 17px;
    font-weight: 700;
    min-height: 44px;
    padding: 4px 4px;
}
QPushButton#CaptureNgButton {
    background: #503332;
    border-color: #e5534b;
}
QPushButton#CaptureOkButton:hover, QPushButton#CaptureNgButton:hover {
    border-color: #f2f4f5;
}
QPushButton#CaptureOkButton:disabled, QPushButton#CaptureNgButton:disabled {
    background: #272727;
    border-color: #3a3a3a;
    color: #777777;
}
QPushButton#AlertButton {
    background: #352524;
    border-color: #906261;
    color: #efa59d;
}
QPushButton#AlertButton:hover {
    background: #503332;
    border-color: #f0857d;
    color: #fff1ef;
}
QTableWidget {
    alternate-background-color: #1b1b1b;
    background: #292929;
    border: 1px solid #404040;
    border-radius: 4px;
    color: #d9dcde;
    gridline-color: #363636;
    selection-background-color: #3a5a6c;
    selection-color: #eef9fc;
}
QHeaderView::section {
    background: #333333;
    border: none;
    border-bottom: 1px solid #555555;
    color: #c7ced3;
    font-weight: 700;
    padding: 7px;
}
QTabWidget::pane {
    border: 1px solid #404040;
    border-radius: 8px;
    border-top-left-radius: 0;
    background: #1b1b1b;
}
QTabBar::tab {
    background: #333333;
    color: #c7ced3;
    border: 1px solid #404040;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
    margin-right: 3px;
    padding: 10px 16px;
}
QTabBar::tab:selected {
    background: #26353e;
    color: #eef9fc;
    border-color: #8fb7cc;
    border-bottom: 2px solid #8eb4c9;
}
QTabBar::tab:hover {
    background: #3a4650;
}
QProgressBar {
    background: #1b1b1b;
    border: 1px solid #555555;
    border-radius: 4px;
    color: #d9dcde;
    min-height: 18px;
    text-align: center;
}
QProgressBar::chunk {
    background: #8eb4c9;
    border-radius: 3px;
}
QCheckBox {
    color: #d9dcde;
    spacing: 7px;
}
QRadioButton {
    color: #d9dcde;
    spacing: 7px;
}
QCheckBox::indicator {
    background: #1b1b1b;
    border: 1px solid #5e5e5e;
    border-radius: 3px;
    height: 16px;
    width: 16px;
}
QCheckBox::indicator:checked {
    background: #8eb4c9;
    border-color: #8eb4c9;
}
QRadioButton::indicator {
    background: #1b1b1b;
    border: 1px solid #5e5e5e;
    border-radius: 8px;
    height: 16px;
    width: 16px;
}
QRadioButton::indicator:checked {
    background: #8eb4c9;
    border-color: #8eb4c9;
}
QScrollBar:vertical {
    background: transparent;
    margin: 2px;
    width: 10px;
}
QScrollBar::handle:vertical {
    background: #5e5e5e;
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
    background: #5e5e5e;
    border-radius: 4px;
    min-width: 24px;
}
QScrollBar::add-line, QScrollBar::sub-line {
    height: 0;
    width: 0;
}
QPushButton#HeaderToggle {
    background: #1b1b1b;
    border: 1px solid #555555;
    border-radius: 0;
    color: #c4c8cc;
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
    background: #444444;
    color: #f7fcfe;
}
QPushButton#HeaderToggle:checked {
    background: #3a5a6c;
    border-color: #8fb7cc;
    color: #eef9fc;
    font-weight: 700;
}
QLabel#QuickTitle {
    color: #f2f4f5;
    font-size: 22px;
    font-weight: 700;
}
QLabel#QuickSubtitle {
    color: #9aa1a7;
    font-size: 14px;
}
QFrame#QuickStepCard {
    background: #292929;
    border: 1px solid #404040;
    border-radius: 10px;
}
QLabel#StepBadge {
    background: #3a5a6c;
    border: 1px solid #8fb7cc;
    border-radius: 15px;
    color: #eef9fc;
    font-size: 15px;
    font-weight: 700;
}
QLabel#QuickStepTitle {
    color: #f2f4f5;
    font-size: 16px;
    font-weight: 700;
}
QLabel#QuickHint {
    color: #9aa1a7;
}
QLabel#QuickPath {
    background: #1b1b1b;
    border: 1px solid #404040;
    border-radius: 4px;
    color: #d2d6d9;
    min-height: 30px;
    padding: 3px 8px;
}
QLabel#QuickCount {
    color: #a9cfe0;
    font-weight: 700;
}
QRadioButton#PresetOption {
    font-size: 14px;
    font-weight: 700;
}
QPushButton#StartButton {
    background: #3a5a6c;
    border: 2px solid #8fb7cc;
    border-radius: 6px;
    color: #eef9fc;
    font-size: 17px;
    font-weight: 700;
    min-height: 50px;
    padding: 6px 28px;
}
QPushButton#StartButton:hover {
    background: #486c80;
    border-color: #b4d3e2;
    color: #f7fcfe;
}
QPushButton#StartButton:disabled {
    background: #272727;
    border-color: #3a3a3a;
    color: #777777;
}
QLabel#QuickStatus, QLabel#ResultSummary {
    background: #26353e;
    border-left: 3px solid #8eb4c9;
    color: #cfe3ec;
    font-size: 14px;
    padding: 9px 11px;
}
QLabel#QuickStatus[state="warning"], QLabel#ResultSummary[state="warning"] {
    background: #3d3523;
    border-left-color: #d9b46c;
    color: #ecd9ae;
}
QLabel#QuickStatus[state="error"], QLabel#ResultSummary[state="error"], QLabel#NoNgWarning {
    background: #352524;
    border-left: 3px solid #f0857d;
    color: #efa59d;
    padding: 9px 11px;
}
QPushButton#HeaderIconButton {
    background: #1b1b1b;
    border: 1px solid #555555;
    border-radius: 5px;
    min-height: 26px;
    min-width: 22px;
    padding: 3px 8px;
}
QPushButton#HeaderIconButton:hover {
    background: #444444;
    border-color: #8fb7cc;
}
QLabel#ProjectName {
    color: #f2f4f5;
    font-size: 20px;
    font-weight: 700;
}
QLabel#StatusBadge {
    background: #333333;
    border: 1px solid #555555;
    border-radius: 9px;
    color: #c4c8cc;
    font-weight: 700;
    min-height: 18px;
    padding: 1px 10px;
}
QLabel#StatusBadge[state="ok"] {
    background: #3a5a6c;
    border-color: #8fb7cc;
    color: #eef9fc;
}
QLabel#StatusBadge[state="warning"] {
    background: #3d3523;
    border-color: #d9b46c;
    color: #ecd9ae;
}
QLabel#StatusBadge[state="error"] {
    background: #352524;
    border-color: #f0857d;
    color: #efa59d;
}
QLabel#StatusBadge[state="current"] {
    background: transparent;
    border-color: #8fb7cc;
    color: #a9cfe0;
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
    background: #292929;
    border: 1px solid #404040;
    border-radius: 8px;
}
QFrame#ProjectRow[current="true"] {
    background: #26353e;
    border: 1px solid #8fb7cc;
}
QLabel#ProjectRowName {
    color: #f2f4f5;
    font-size: 15px;
    font-weight: 700;
}
QLabel#ProjectRowPath {
    color: #9aa1a7;
    font-size: 12px;
}
QLabel#HardwareStatus {
    color: #cfe3ec;
}
QLabel#HardwareStatus[state="warning"] {
    color: #ecd9ae;
}
QLabel#HardwareStatus[state="error"] {
    color: #efa59d;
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
QLabel#ChartSwatch[series="in_time"] {
    background: #8fb7cc;
}
QLabel#ChartSwatch[series="missed"] {
    background: #f0857d;
}
QFrame#OutcomeTile {
    background: #1b1b1b;
    border: 1px solid #404040;
    border-radius: 8px;
}
QFrame#OutcomeTile[state="error"] {
    background: #352524;
    border: 1px solid #906261;
}
QLabel#OutcomeValue {
    color: #f2f4f5;
    font-size: 24px;
    font-weight: 700;
}
QLabel#OutcomeCaption {
    color: #c4c8cc;
    font-size: 12px;
}
QLabel#OutcomeSymbol {
    font-size: 16px;
    font-weight: 700;
}
QLabel#OutcomeSymbol[kind="ok"] {
    color: #8fb7cc;
}
QLabel#OutcomeSymbol[kind="error"] {
    color: #f0857d;
}
QFrame#Card {
    background: #292929;
    border: 1px solid #404040;
    border-radius: 10px;
}
QLabel#CardTitle {
    color: #f2f4f5;
    font-size: 16px;
    font-weight: 700;
}
QLabel#CardText {
    color: #9aa1a7;
}
QLabel#TagLabel {
    background: #333333;
    border: 1px solid #555555;
    border-radius: 9px;
    color: #c4c8cc;
    font-size: 12px;
    font-weight: 600;
    min-height: 18px;
    padding: 1px 10px;
}
QLabel#TagLabel[state="required"] {
    background: #26353e;
    border-color: #8fb7cc;
    color: #a9cfe0;
}
QFrame#StatTile {
    background: #1b1b1b;
    border: 1px solid #404040;
    border-radius: 8px;
}
QLabel#StatValue {
    color: #f2f4f5;
    font-size: 20px;
    font-weight: 700;
}
QLabel#StatValue[state="error"] {
    color: #efa59d;
}
QLabel#StatCaption {
    color: #9aa1a7;
    font-size: 12px;
}
QLabel#CheckBanner {
    background: #26353e;
    border-left: 3px solid #8eb4c9;
    border-radius: 4px;
    color: #cfe3ec;
    font-weight: 600;
    padding: 9px 12px;
}
QLabel#CheckBanner[state="warning"] {
    background: #3d3523;
    border-left: 3px solid #d9b46c;
    color: #ecd9ae;
}
QLabel#CheckBanner[state="error"] {
    background: #352524;
    border-left: 3px solid #f0857d;
    color: #efa59d;
}
QLabel#ViewerStatus {
    color: #c4c8cc;
    padding: 0 4px;
}
QLabel#ViewerStatus[state="warning"] {
    color: #ecd9ae;
}
QLabel#ViewerStatus[state="error"] {
    color: #efa59d;
}
QWidget#LoadingPage {
    background: #202020;
    border: 1px solid #555555;
}
QLabel#LoadingTitle {
    color: #f2f4f5;
    font-size: 34px;
    font-weight: 700;
}
QLabel#LoadingSubtitle {
    color: #9aa1a7;
    font-size: 15px;
}
QFrame#LoadingCard {
    background: #292929;
    border: 1px solid #404040;
    border-radius: 10px;
}
QFrame#LoadingDivider {
    background: #363636;
    border: none;
    max-height: 1px;
    min-height: 1px;
}
QLabel#LoadingStepName {
    color: #d9dcde;
    font-size: 15px;
    font-weight: 600;
}
QLabel#LoadingStepName[state="pending"], QLabel#LoadingStepName[state="skipped"] {
    color: #9aa1a7;
}
QLabel#LoadingStepDetail {
    color: #9aa1a7;
    font-size: 13px;
}
QLabel#LoadingStepDetail[state="running"] {
    color: #a9cfe0;
}
QLabel#LoadingStepDetail[state="warning"] {
    color: #ecd9ae;
}
QLabel#LoadingStepDetail[state="failed"] {
    color: #efa59d;
}
QLabel#LoadingHint {
    background: #26353e;
    border-radius: 8px;
    color: #cfe3ec;
    font-size: 13px;
    padding: 9px 14px;
}
QLabel#LoadingElapsed {
    color: #9aa1a7;
    font-size: 13px;
}
QLabel#LoadingError {
    background: #352524;
    border: 1px solid #906261;
    border-radius: 8px;
    color: #efa59d;
    font-size: 13px;
    padding: 10px 14px;
}
"""

_LIGHT_ONLY_STYLE = """
QPushButton#PrimaryButton, QPushButton#StartButton {
    background: #4f7a92;
    border-color: #426c82;
    color: #ffffff;
}
QPushButton#PrimaryButton:hover, QPushButton#StartButton:hover {
    background: #426c82;
    border-color: #35596d;
    color: #ffffff;
}
QPushButton#PrimaryButton:disabled, QPushButton#StartButton:disabled {
    background: #eef0f2;
    border-color: #dde2e6;
    color: #9aa3ab;
}
"""

# Every colour of the dark sheet and its counterpart in the light sheet.
_LIGHT_BY_DARK = {
    "#171717": "#e8ecef",  # image placeholder background
    "#1b1b1b": "#fbfcfd",  # navigation, inputs, lists
    "#1b423f": "#d8f0ed",  # save-as-OK button
    "#1fa99d": "#0c8f86",  # chart series: good images
    "#202020": "#f4f6f8",  # window background
    "#26353e": "#e9f4f8",  # information background, pressed button, selected card
    "#272727": "#eef0f2",  # disabled background
    "#292929": "#ffffff",  # header, cards, group boxes, dialogs, tables
    "#333333": "#f1f4f6",  # buttons, table headers, tabs
    "#352524": "#fdecea",  # alert background
    "#363636": "#e3e8ec",  # dividers and grid lines
    "#3a3a3a": "#dde2e6",  # disabled border
    "#3a4650": "#e5eef4",  # tab hover
    "#3a5a6c": "#d9eaf2",  # selection and primary background
    "#3d3523": "#fff4d6",  # warning background
    "#404040": "#d9dfe5",  # subtle border
    "#444444": "#e9eff3",  # button hover
    "#47748c": "#4f7a92",  # text selection background
    "#486c80": "#c5dfea",  # hover on an accent surface
    "#503332": "#fbe1de",  # alert hover background
    "#555555": "#aab5bf",  # control border
    "#5e5e5e": "#b3bcc4",  # checkbox border, scrollbar handle
    "#777777": "#9aa3ab",  # disabled button text
    "#7d7d7d": "#9aa3ac",  # disabled input text
    "#8a9096": "#6d7c8a",  # placeholder text
    "#8eb4c9": "#587f96",  # accent fill
    "#8fb7cc": "#4f7a92",  # accent line and focus ring
    "#906261": "#e0a09c",  # alert border
    "#9aa1a7": "#5f6f7d",  # muted text
    "#a9cfe0": "#3f6a81",  # accent text
    "#b4d3e2": "#426c82",  # accent hover border
    "#c4c8cc": "#36434d",  # navigation text
    "#c7ced3": "#3a4a56",  # table header and tab text
    "#cfe3ec": "#1f4a5c",  # information text
    "#d2d6d9": "#273740",  # secondary text
    "#d9b46c": "#d99a00",  # warning accent
    "#d9dcde": "#151c21",  # primary text
    "#e5534b": "#c9372c",  # chart series: defect images
    "#ecd9ae": "#7a5600",  # warning text
    "#eef9fc": "#174453",  # text on an accent surface
    "#efa59d": "#9a3932",  # alert text
    "#f0857d": "#c9372c",  # alert accent
    "#f2f4f5": "#0d1317",  # strong text
    "#f7fcfe": "#0f3340",  # hover text on an accent surface
    "#fff1ef": "#7d1a14",  # alert hover text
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
        "window": "#202020",
        "surface": "#292929",
        "input": "#1b1b1b",
        "text": "#d9dcde",
        "muted_text": "#9aa1a7",
        "disabled_text": "#777777",
        "button": "#333333",
        "accent": "#8fb7cc",
        "selection": "#47748c",
        "selection_text": "#ffffff",
        "border": "#555555",
        "strong_text": "#f2f4f5",
        "subtle_border": "#404040",
        "grid": "#363636",
        "ok": "#8fb7cc",
        "warning": "#d9b46c",
        "error": "#f0857d",
        "placeholder": "#171717",
        "series_good": "#1fa99d",
        "series_ng": "#e5534b",
        "accent_surface": "#26353e",
        "accent_text": "#a9cfe0",
        "warning_text": "#ecd9ae",
        "error_text": "#efa59d",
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
