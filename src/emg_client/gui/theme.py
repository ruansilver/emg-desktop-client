"""Theme tokens and QSS rules shared by the workbench, monitors, and panels."""

from __future__ import annotations

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QWidget

APP_FONT_FAMILIES = [
    "Noto Sans CJK SC",
    "Microsoft YaHei UI",
    "PingFang SC",
    "Inter",
    "Sans Serif",
]

PALETTES: dict[str, dict[str, str]] = {
    "light": {
        "canvas": "#F2F5F7",
        "surface": "#FFFFFF",
        "surface_subtle": "#F7F9FB",
        "inset": "#F8FAFC",
        "border": "#CBD4DF",
        "border_subtle": "#E2E8F0",
        "text": "#202936",
        "muted": "#566575",
        "accent": "#5746B2",
        "accent_hover": "#48389E",
        "accent_soft": "#EFEFFD",
        "selected": "#E8EEF8",
        "focus": "#5746B2",
        "signal": "#0A8754",
        "signal_soft": "#E2F4EC",
        "video_stage": "#161E29",
        "positive": "#1D734C",
        "positive_bg": "#E4F5EC",
        "warning": "#956000",
        "warning_bg": "#FEF3D6",
        "danger": "#B5313F",
        "danger_bg": "#FCE8EA",
        "mock": "#4B3EA8",
        "mock_bg": "#ECE9FC",
        "scrollbar": "#C3CEDB",
        "scrollbar_hover": "#98A7B8",
    },
    "dark": {
        "canvas": "#0F141C",
        "surface": "#171F2B",
        "surface_subtle": "#131A24",
        "inset": "#1C2635",
        "border": "#2E3B4E",
        "border_subtle": "#232E3E",
        "text": "#E7EEF7",
        "muted": "#9AA9BC",
        "accent": "#6858D6",
        "accent_hover": "#796AE3",
        "accent_soft": "#26224A",
        "selected": "#233247",
        "focus": "#8B7DF2",
        "signal": "#2DD496",
        "signal_soft": "#14352B",
        "video_stage": "#0B1017",
        "positive": "#67D8A1",
        "positive_bg": "#153628",
        "warning": "#F5C15C",
        "warning_bg": "#3D2D12",
        "danger": "#F28591",
        "danger_bg": "#401D24",
        "mock": "#BDB3FF",
        "mock_bg": "#292352",
        "scrollbar": "#36465C",
        "scrollbar_hover": "#4B5F7A",
    },
}


def get_theme_tokens(theme: str) -> dict[str, str]:
    return PALETTES["dark" if theme == "dark" else "light"]


def _stylesheet(tokens: dict[str, str]) -> str:
    rules = f"""
    QWidget {{
        color: {tokens['text']};
        font-size: 13px;
    }}
    QMainWindow, QWidget#workspace, QDialog {{
        background: {tokens['canvas']};
    }}
    QFrame#workbenchHeader {{
        background: {tokens['surface']};
        border-bottom: 1px solid {tokens['border']};
    }}
    QFrame#workbenchTaskBar {{
        background: {tokens['surface']};
        border: 1px solid {tokens['border']};
        border-radius: 12px;
    }}
    QFrame[role="surface"] {{
        background: {tokens['surface']};
        border: 1px solid {tokens['border']};
        border-radius: 14px;
    }}
    QFrame#parameterDrawer[overlay="true"] {{
        border: 1px solid {tokens['border']};
        border-left: 3px solid {tokens['accent']};
        border-top-right-radius: 0px;
        border-bottom-right-radius: 0px;
    }}
    QFrame[role="monitorPane"] {{
        background: {tokens['surface']};
        border: 1px solid {tokens['border']};
        border-radius: 14px;
    }}
    QFrame[role="inset"] {{
        background: {tokens['surface_subtle']};
        border: 1px solid {tokens['border_subtle']};
        border-radius: 10px;
    }}
    QFrame[role="subtleCard"] {{
        background: {tokens['surface_subtle']};
        border: 1px solid {tokens['border_subtle']};
        border-radius: 12px;
    }}
    QFrame[role="divider"] {{
        background: {tokens['border_subtle']};
        max-height: 1px;
        min-height: 1px;
    }}
    QLabel[role="muted"] {{
        color: {tokens['muted']};
        font-size: 12px;
    }}
    QLabel[role="caption"] {{
        color: {tokens['muted']};
        font-size: 12px;
    }}
    QLabel[role="caption"][tone="warning"] {{
        color: {tokens['warning']};
    }}
    QLabel[role="caption"][tone="danger"] {{
        color: {tokens['danger']};
    }}
    QLabel[role="caption"][tone="positive"] {{
        color: {tokens['positive']};
    }}
    QLabel[role="danger"] {{
        color: {tokens['danger']};
    }}
    QLabel[role="positive"] {{
        color: {tokens['positive']};
    }}
    QLabel[role="warning"] {{
        color: {tokens['warning']};
    }}
    QLabel[role="heading"] {{
        font-size: 17px;
        font-weight: 700;
    }}
    QLabel[role="pageTitle"] {{
        font-size: 19px;
        font-weight: 700;
    }}
    QLabel[role="monitorTitle"] {{
        font-size: 14px;
        font-weight: 650;
    }}
    QLabel[role="sectionTitle"] {{
        font-size: 13px;
        font-weight: 650;
    }}
    QLabel[role="monoValue"] {{
        font-size: 13px;
        font-weight: 600;
    }}
    QLabel[role="metric"] {{
        min-height: 18px;
        padding: 2px 9px;
        border-radius: 10px;
        background: {tokens['surface_subtle']};
        border: 1px solid {tokens['border_subtle']};
        color: {tokens['text']};
        font-size: 12px;
        font-weight: 500;
    }}
    QFrame[role="metric"] {{
        min-height: 22px;
        padding: 0px;
        border-radius: 10px;
        background: {tokens['surface_subtle']};
        border: 1px solid {tokens['border_subtle']};
    }}
    QFrame[role="metric"] QLabel {{
        background: transparent;
        border: 0;
        color: {tokens['text']};
        font-size: 12px;
        font-weight: 500;
    }}
    QFrame[role="banner"] {{
        background: {tokens['surface']};
        border: 1px solid {tokens['border']};
        border-radius: 10px;
        margin: 6px 12px 0 12px;
    }}
    QFrame[role="banner"][tone="danger"] {{
        background: {tokens['danger_bg']};
        border: 1px solid {tokens['danger']};
    }}
    QFrame[role="banner"][tone="warning"] {{
        background: {tokens['warning_bg']};
        border: 1px solid {tokens['warning']};
    }}
    QFrame[role="banner"][tone="positive"] {{
        background: {tokens['positive_bg']};
        border: 1px solid {tokens['positive']};
    }}
    QPushButton, QToolButton {{
        background: {tokens['surface']};
        border: 1px solid {tokens['border']};
        border-radius: 9px;
        min-height: 28px;
        padding: 4px 12px;
        font-weight: 500;
    }}
    QPushButton:hover, QToolButton:hover {{
        background: {tokens['surface_subtle']};
        border-color: {tokens['muted']};
    }}
    QPushButton:checked, QToolButton:checked {{
        background: {tokens['accent_soft']};
        border-color: {tokens['accent']};
        color: {tokens['accent']};
        font-weight: 650;
    }}
    QPushButton[role="navTab"] {{
        background: transparent;
        border: 1px solid transparent;
        border-radius: 10px;
        min-height: 28px;
        padding: 4px 14px;
        color: {tokens['muted']};
        font-weight: 600;
    }}
    QPushButton[role="navTab"]:hover {{
        background: {tokens['surface_subtle']};
        color: {tokens['text']};
    }}
    QPushButton[role="navTab"]:checked {{
        background: {tokens['accent_soft']};
        border: 1px solid {tokens['accent']};
        color: {tokens['accent']};
    }}
    QPushButton[role="ghost"], QToolButton[role="ghost"] {{
        background: transparent;
        border: 1px solid {tokens['border_subtle']};
        border-radius: 8px;
        min-height: 24px;
        padding: 2px 10px;
        font-size: 12px;
    }}
    QPushButton[role="ghost"]:hover, QToolButton[role="ghost"]:hover {{
        background: {tokens['surface_subtle']};
        border-color: {tokens['border']};
    }}
    QPushButton[role="ghost"]:checked, QToolButton[role="ghost"]:checked {{
        background: {tokens['accent_soft']};
        border-color: {tokens['accent']};
        color: {tokens['accent']};
    }}
    QPushButton[role="compactGhost"] {{
        background: transparent;
        border: 1px solid {tokens['border_subtle']};
        border-radius: 8px;
        min-height: 24px;
        padding: 2px 7px;
        font-size: 12px;
    }}
    QPushButton[role="compactGhost"]:hover {{
        background: {tokens['surface_subtle']};
        border-color: {tokens['border']};
    }}
    QPushButton[role="compactGhost"]:checked {{
        background: {tokens['accent_soft']};
        border-color: {tokens['accent']};
        color: {tokens['accent']};
    }}
    QPushButton[role="tinyGhost"] {{
        background: transparent;
        border: 1px solid {tokens['border_subtle']};
        border-radius: 7px;
        min-height: 20px;
        padding: 1px 7px;
        font-size: 11px;
        color: {tokens['muted']};
    }}
    QPushButton[role="tinyGhost"]:hover {{
        background: {tokens['surface_subtle']};
        border-color: {tokens['border']};
        color: {tokens['text']};
    }}
    QPushButton[role="chipToggle"] {{
        background: transparent;
        border: 1px solid {tokens['border_subtle']};
        border-radius: 6px;
        min-height: 22px;
        padding: 1px 4px;
        font-size: 11px;
        font-weight: 600;
    }}
    QPushButton[role="chipToggle"]:hover {{
        background: {tokens['surface_subtle']};
        border-color: {tokens['border']};
    }}
    QPushButton[role="chipToggle"]:checked {{
        background: {tokens['accent_soft']};
        border-color: {tokens['accent']};
        color: {tokens['accent']};
    }}
    QPushButton[role="accent"] {{
        background: {tokens['accent']};
        color: #FFFFFF;
        border: 1px solid {tokens['accent']};
        font-weight: 650;
    }}
    QPushButton[role="accent"]:hover {{
        background: {tokens['accent_hover']};
        border-color: {tokens['accent_hover']};
    }}
    QPushButton[role="accent"]:disabled {{
        background: {tokens['surface_subtle']};
        color: {tokens['muted']};
        border-color: {tokens['border']};
    }}
    QPushButton[role="danger"] {{
        background: {tokens['surface']};
        color: {tokens['danger']};
        border: 1px solid {tokens['danger']};
        font-weight: 600;
    }}
    QPushButton[role="danger"]:hover {{
        background: {tokens['danger_bg']};
    }}
    QPushButton[role="danger"]:disabled {{
        background: {tokens['surface_subtle']};
        color: {tokens['muted']};
        border-color: {tokens['border_subtle']};
    }}
    QPushButton:disabled, QToolButton:disabled {{
        background: {tokens['inset']};
        color: {tokens['muted']};
        border-color: {tokens['border_subtle']};
    }}
    QToolButton[role="section"] {{
        background: transparent;
        border: 1px solid transparent;
        border-radius: 8px;
        font-weight: 650;
        text-align: left;
        padding: 4px 6px;
        min-height: 24px;
    }}
    QToolButton[role="section"]:hover {{
        background: {tokens['surface_subtle']};
    }}
    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit, QPlainTextEdit {{
        background: {tokens['surface']};
        border: 1px solid {tokens['border']};
        border-radius: 8px;
        min-height: 28px;
        padding: 3px 9px;
        selection-background-color: {tokens['selected']};
        selection-color: {tokens['text']};
    }}
    QComboBox[role="compactCombo"] {{
        min-height: 24px;
        padding: 1px 8px;
        font-size: 12px;
    }}
    QSpinBox, QDoubleSpinBox {{
        padding: 2px 29px 2px 9px;
    }}
    #emgDevicePanel QSpinBox:disabled, #emgDevicePanel QDoubleSpinBox:disabled,
    #emgDevicePanel QComboBox:disabled {{
        background: {tokens['surface_subtle']};
        border-color: {tokens['border_subtle']};
        color: {tokens['muted']};
    }}
    #emgDevicePanel QCheckBox:disabled, #emgDevicePanel QLabel:disabled {{
        color: {tokens['muted']};
    }}
    QSpinBox::up-button, QDoubleSpinBox::up-button {{
        subcontrol-origin: border;
        subcontrol-position: top right;
        width: 18px;
        right: 4px;
        top: 2px;
    }}
    QSpinBox::down-button, QDoubleSpinBox::down-button {{
        subcontrol-origin: border;
        subcontrol-position: bottom right;
        width: 18px;
        right: 4px;
        bottom: 2px;
    }}
    QComboBox::drop-down {{
        border: 0;
        width: 22px;
        border-top-right-radius: 8px;
        border-bottom-right-radius: 8px;
    }}
    QListWidget, QTableWidget, QTableView {{
        background: {tokens['surface']};
        border: 1px solid {tokens['border']};
        border-radius: 10px;
        padding: 1px;
        alternate-background-color: {tokens['surface_subtle']};
        gridline-color: {tokens['border_subtle']};
        selection-background-color: {tokens['accent_soft']};
        selection-color: {tokens['text']};
    }}
    QTableWidget::item, QTableView::item {{
        padding: 5px 8px;
    }}
    QTableWidget::item:selected, QTableView::item:selected {{
        background: {tokens['accent_soft']};
        color: {tokens['text']};
    }}
    QHeaderView::section {{
        background: {tokens['surface_subtle']};
        color: {tokens['muted']};
        border: 0;
        border-bottom: 1px solid {tokens['border']};
        border-right: 1px solid {tokens['border_subtle']};
        padding: 6px 8px;
        font-size: 12px;
        font-weight: 650;
    }}
    QComboBox QAbstractItemView {{
        background: {tokens['surface']};
        color: {tokens['text']};
        border: 1px solid {tokens['border']};
        border-radius: 8px;
        padding: 2px;
        selection-background-color: {tokens['accent_soft']};
        selection-color: {tokens['text']};
    }}
    QProgressBar {{
        background: {tokens['inset']};
        border: 1px solid {tokens['border_subtle']};
        border-radius: 8px;
        min-height: 16px;
        text-align: center;
        font-size: 11px;
        color: {tokens['text']};
    }}
    QProgressBar::chunk {{
        background: {tokens['accent']};
        border-radius: 7px;
    }}
    QGroupBox {{
        background: {tokens['surface']};
        border: 1px solid {tokens['border']};
        border-radius: 12px;
        margin-top: 10px;
        padding: 12px 10px 10px 10px;
        font-weight: 650;
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        left: 10px;
        padding: 0 4px;
        color: {tokens['text']};
    }}
    QPushButton:focus, QToolButton:focus, QLineEdit:focus, QComboBox:focus,
    QSpinBox:focus, QDoubleSpinBox:focus, QListWidget:focus, QTableWidget:focus, QTableView:focus,
    QTextEdit:focus, QPlainTextEdit:focus, QCheckBox:focus {{
        border: 1px solid {tokens['focus']};
        outline: none;
    }}
    QScrollArea {{
        background: transparent;
        border: 0;
    }}
    QScrollArea > QWidget > QWidget, QWidget#drawerStack {{
        background: transparent;
    }}
    QSplitter::handle {{
        background: {tokens['border_subtle']};
    }}
    QSplitter::handle:hover {{
        background: {tokens['accent']};
    }}
    QScrollBar:vertical {{
        background: transparent;
        width: 8px;
        margin: 2px;
    }}
    QScrollBar::handle:vertical {{
        background: {tokens['scrollbar']};
        border-radius: 4px;
        min-height: 24px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {tokens['scrollbar_hover']};
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
        height: 0;
        background: transparent;
    }}
    QScrollBar:horizontal {{
        background: transparent;
        height: 8px;
        margin: 2px;
    }}
    QScrollBar::handle:horizontal {{
        background: {tokens['scrollbar']};
        border-radius: 4px;
        min-width: 24px;
    }}
    QScrollBar::handle:horizontal:hover {{
        background: {tokens['scrollbar_hover']};
    }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
    QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
        width: 0;
        background: transparent;
    }}
    """
    for tone in ("positive", "warning", "danger", "mock", "accent"):
        bg_key = "accent_soft" if tone == "accent" else f"{tone}_bg"
        border_key = tone if tone in ("warning", "danger") else bg_key
        rules += (
            f'QLabel[role="metric"][tone="{tone}"] {{'
            f'color: {tokens[tone]}; background: {tokens[bg_key]}; '
            f'border-color: {tokens[border_key]}; }}\n'
            f'QFrame[role="metric"][tone="{tone}"] {{'
            f'background: {tokens[bg_key]}; '
            f'border-color: {tokens[border_key]}; }}\n'
            f'QFrame[role="metric"][tone="{tone}"] QLabel {{'
            f'color: {tokens[tone]}; }}\n'
        )
    rules += (
        f'QLabel[role="metric"][clickable="true"]:hover, '
        f'QFrame[role="metric"][clickable="true"]:hover {{'
        f'border-color: {tokens["accent"]}; }}\n'
        f'QLabel[role="metric"][clickable="true"]:focus {{'
        f'border: 2px solid {tokens["focus"]}; padding: 1px 8px; outline: none; }}\n'
        f'QFrame[role="metric"][clickable="true"]:focus {{'
        f'border: 2px solid {tokens["focus"]}; outline: none; }}\n'
    )
    return rules


LIGHT_THEME_QSS = _stylesheet(PALETTES["light"])
DARK_THEME_QSS = _stylesheet(PALETTES["dark"])


def _palette_for_theme(theme: str) -> QPalette:
    tokens = get_theme_tokens(theme)
    palette = QPalette()
    for role, token in (
        (QPalette.ColorRole.Window, "canvas"),
        (QPalette.ColorRole.Base, "surface_subtle"),
        (QPalette.ColorRole.AlternateBase, "surface"),
        (QPalette.ColorRole.Button, "surface"),
        (QPalette.ColorRole.WindowText, "text"),
        (QPalette.ColorRole.ButtonText, "text"),
        (QPalette.ColorRole.Text, "text"),
        (QPalette.ColorRole.Mid, "muted"),
        (QPalette.ColorRole.Midlight, "border_subtle"),
        (QPalette.ColorRole.Highlight, "selected"),
        (QPalette.ColorRole.HighlightedText, "text"),
    ):
        palette.setColor(role, QColor(tokens[token]))
    return palette


def apply_application_theme(app: QApplication, theme: str) -> None:
    """Apply the shared palette and stylesheet once at the application boundary."""
    normalized = "dark" if theme == "dark" else "light"
    if app.property("emg_theme") == normalized:
        return
    app.setPalette(_palette_for_theme(normalized))
    app.setStyleSheet(DARK_THEME_QSS if normalized == "dark" else LIGHT_THEME_QSS)
    app.setProperty("emg_theme", normalized)


def apply_widget_theme(widget: QWidget, theme: str) -> None:
    """Apply a local theme to standalone widgets outside the main application tree."""
    normalized = "dark" if theme == "dark" else "light"
    widget.setPalette(_palette_for_theme(normalized))
    widget.setStyleSheet(DARK_THEME_QSS if normalized == "dark" else LIGHT_THEME_QSS)


__all__ = [
    "APP_FONT_FAMILIES",
    "DARK_THEME_QSS",
    "LIGHT_THEME_QSS",
    "PALETTES",
    "apply_application_theme",
    "apply_widget_theme",
    "get_theme_tokens",
]
