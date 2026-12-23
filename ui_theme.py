"""Stitch iOS Menu Redesign stylesheets for PySide6: Dark (exact Stitch), OLED (#000000), and Light."""

from __future__ import annotations

UI_THEMES = ("Dark", "OLED", "Light")


_PALETTES: dict[str, dict[str, str]] = {
    "Dark": {
        "bg": "#0B0E15",
        "surface": "#10131B",
        "card": "#181C23",
        "surface_container": "#1C2027",
        "surface_high": "#262A32",
        "surface_highest": "#31353D",
        "border": "#2D3038",
        "border_strong": "#43474F",
        "text": "#F2F4FA",
        "text_muted": "#A8ABB5",
        "primary": "#0066CC",
        "primary_hover": "#1578DC",
        "primary_pressed": "#0055AD",
        "primary_container": "#1B2E4B",
        "on_primary_container": "#AAC7FF",
        "success_container": "#122B1D",
        "on_success_container": "#7AE59B",
        "error": "#D9382E",
        "error_container": "#3B1214",
        "on_error_container": "#FFB4AB",
        "groove": "#31353D",
        "handle": "#FFFFFF",
        "input_bg": "#0B0E15",
        "menu_bg": "#181C23",
    },
    "OLED": {
        "bg": "#000000",
        "surface": "#000000",
        "card": "#0B0D12",
        "surface_container": "#11141B",
        "surface_high": "#191D26",
        "surface_highest": "#252A36",
        "border": "#232730",
        "border_strong": "#3B404D",
        "text": "#F2F4FA",
        "text_muted": "#989CA8",
        "primary": "#0066CC",
        "primary_hover": "#1578DC",
        "primary_pressed": "#0055AD",
        "primary_container": "#152640",
        "on_primary_container": "#AAC7FF",
        "success_container": "#0D2417",
        "on_success_container": "#7AE59B",
        "error": "#D9382E",
        "error_container": "#330E10",
        "on_error_container": "#FFB4AB",
        "groove": "#232730",
        "handle": "#F2F4FA",
        "input_bg": "#000000",
        "menu_bg": "#0B0D12",
    },
    "Light": {
        "bg": "#F2F2F7",
        "surface": "#F2F2F7",
        "card": "#FFFFFF",
        "surface_container": "#E5E5EA",
        "surface_high": "#ECECF2",
        "surface_highest": "#FFFFFF",
        "border": "#D8D8DF",
        "border_strong": "#BFC0CA",
        "text": "#1C1C1E",
        "text_muted": "#636366",
        "primary": "#007AFF",
        "primary_hover": "#1A88FF",
        "primary_pressed": "#0062CC",
        "primary_container": "#E1EEFF",
        "on_primary_container": "#0055B3",
        "success_container": "#DFF5E6",
        "on_success_container": "#166534",
        "error": "#D9382E",
        "error_container": "#FDE8E8",
        "on_error_container": "#B91C1C",
        "groove": "#D1D1D6",
        "handle": "#FFFFFF",
        "input_bg": "#F7F7FA",
        "menu_bg": "#FFFFFF",
    },
}


def get_palette(theme: str = "Dark") -> dict[str, str]:
    return _PALETTES.get(theme, _PALETTES["Dark"])


def build_stylesheet(theme: str = "Dark") -> str:
    p = get_palette(theme)
    return f"""
QWidget {{
    background-color: {p['surface']};
    color: {p['text']};
    font-family: "Segoe UI Variable", "Segoe UI", sans-serif;
    font-size: 13px;
}}

QScrollArea, QScrollArea > QWidget, QScrollArea > QWidget > QWidget {{
    background-color: {p['surface']};
    border: none;
}}

QFrame#iosHeader {{
    background-color: {p['surface']};
    border-bottom: 1px solid {p['border']};
}}

QFrame#iosFooter {{
    background-color: {p['surface']};
    border-top: 1px solid {p['border']};
}}

QLabel {{
    background-color: transparent;
    color: {p['text']};
}}

QLabel#iosStatusTitle {{
    font-size: 15px;
    font-weight: 700;
    color: {p['text']};
}}

QLabel#iosStatusBadge, QPushButton#iosStatusBadge {{
    background-color: {p['success_container']};
    color: {p['on_success_container']};
    border: none;
    border-radius: 9px;
    min-height: 18px;
    max-height: 20px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 600;
}}

QPushButton#iosStatusBadge:hover {{
    background-color: {p['on_success_container']};
    color: {p['surface']};
}}

QLabel#iosDeviceSub {{
    color: {p['text_muted']};
    font-size: 11.5px;
}}

QLabel#iosSectionHeader {{
    color: {p['text_muted']};
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.7px;
    padding: 10px 4px 4px 4px;
}}

QLabel#iosRowTitle {{
    color: {p['text']};
    font-size: 13px;
    font-weight: 500;
}}

QLabel#iosRowSub {{
    color: {p['text_muted']};
    font-size: 11.5px;
}}

QLabel#iosMonoMuted {{
    font-family: "Cascadia Mono", "Consolas", monospace;
    color: {p['text_muted']};
    font-size: 11.5px;
}}

QLabel#helpFooter {{
    font-family: "Cascadia Mono", "Consolas", monospace;
    color: {p['text_muted']};
    font-size: 11px;
}}

QFrame#iosCard {{
    background-color: {p['card']};
    border: 1px solid {p['border']};
    border-radius: 16px;
}}

QFrame#iosCard QWidget {{
    background-color: transparent;
}}

QFrame#iosCard QComboBox, QFrame#iosCard QSpinBox, QFrame#iosCard QDoubleSpinBox {{
    background-color: {p['surface_high']};
}}

QFrame#iosCard QComboBox#iosInlineCombo {{
    background-color: transparent;
    border: none;
    border-radius: 8px;
    padding: 2px 4px;
    color: {p['text_muted']};
    font-size: 12px;
    font-weight: 500;
}}

QFrame#iosCard QComboBox#iosInlineCombo:hover {{
    background-color: {p['surface_high']};
    color: {p['text']};
}}

QFrame#iosCard QLineEdit, QFrame#iosCard QPlainTextEdit {{
    background-color: {p['input_bg']};
}}

QToolButton#iosQuickTile {{
    background-color: {p['surface_high']};
    color: {p['text']};
    border: 1px solid {p['border']};
    border-radius: 12px;
    padding: 5px 2px 4px 2px;
    font-size: 11px;
    font-weight: 600;
}}

QToolButton#iosQuickTile:hover {{
    background-color: {p['surface_highest']};
    border-color: {p['border_strong']};
}}

QToolButton#iosQuickTile:pressed {{
    background-color: {p['surface_container']};
}}

QPushButton#iosDisclosureBtn {{
    background-color: transparent;
    border: none;
    border-radius: 0px;
    min-height: 40px;
    padding: 0px;
    text-align: left;
}}

QPushButton#iosDisclosureBtn:hover {{
    background-color: {p['surface_container']};
}}

QLabel#iosChevron {{
    color: {p['text_muted']};
    font-size: 16px;
    font-weight: 600;
    padding-left: 2px;
}}

QWidget#iosRowHolder {{
    background-color: transparent;
}}

QFrame#iosDivider {{
    background-color: {p['border']};
    border: none;
    max-height: 1px;
    min-height: 1px;
}}

/* Buttons (exact border-radius <= height/2 so Qt always draws smooth pills) */
QPushButton {{
    background-color: {p['surface_high']};
    color: {p['text']};
    border: 1px solid {p['border']};
    border-radius: 13px;
    min-height: 26px;
    padding: 2px 12px;
    font-size: 12px;
    font-weight: 600;
}}

QPushButton:hover {{
    background-color: {p['surface_highest']};
    border-color: {p['border_strong']};
}}

QPushButton:pressed {{
    background-color: {p['surface_container']};
}}

QPushButton#primaryBtn {{
    background-color: {p['primary']};
    color: #FFFFFF;
    border: none;
    border-radius: 18px;
    min-height: 36px;
    max-height: 36px;
    padding: 0px 16px;
    font-size: 13px;
    font-weight: 600;
}}

QPushButton#primaryBtn:hover {{
    background-color: {p['primary_hover']};
}}

QPushButton#primaryBtn:pressed {{
    background-color: {p['primary_pressed']};
}}

QPushButton#secondaryPillBtn {{
    background-color: {p['surface_high']};
    color: {p['text']};
    border: 1px solid {p['border']};
    border-radius: 15px;
    min-height: 30px;
    max-height: 30px;
    padding: 0px 10px;
    font-size: 12px;
    font-weight: 600;
}}

QPushButton#secondaryPillBtn:hover {{
    background-color: {p['surface_highest']};
    border-color: {p['border_strong']};
}}

QPushButton#tintActionBtn, QFrame#iosCard QPushButton#tintActionBtn {{
    background-color: {p['primary_container']};
    color: {p['on_primary_container']};
    border: 1px solid {p['border']};
    border-radius: 13px;
    min-height: 26px;
    max-height: 26px;
    padding: 0px 12px;
    font-size: 12px;
    font-weight: 600;
}}

QPushButton#tintActionBtn:hover, QFrame#iosCard QPushButton#tintActionBtn:hover {{
    background-color: {p['primary']};
    color: #FFFFFF;
    border-color: {p['primary']};
}}

QPushButton#themePillBtn {{
    background-color: {p['surface_high']};
    color: {p['text_muted']};
    border: 1px solid {p['border']};
    border-radius: 12px;
    min-height: 24px;
    max-height: 24px;
    padding: 0px 10px;
    font-size: 11.5px;
    font-weight: 600;
}}

QPushButton#themePillBtn:hover {{
    background-color: {p['surface_highest']};
    color: {p['text']};
    border-color: {p['border_strong']};
}}

QPushButton#dangerBtn {{
    background-color: {p['error_container']};
    color: {p['on_error_container']};
    border: 1px solid {p['border']};
    border-radius: 12px;
    min-height: 24px;
    max-height: 24px;
    padding: 0px 12px;
    font-size: 11.5px;
    font-weight: 600;
}}

QPushButton#dangerBtn:hover {{
    background-color: {p['error']};
    color: #FFFFFF;
    border-color: {p['error']};
}}

QPushButton#compactPrimaryBtn {{
    background-color: {p['primary']};
    color: #FFFFFF;
    border: none;
    border-radius: 12px;
    min-height: 24px;
    max-height: 24px;
    padding: 0px 11px;
    font-size: 11.5px;
    font-weight: 600;
}}

QPushButton#compactPrimaryBtn:hover {{
    background-color: {p['primary_hover']};
}}

QPushButton#compactPillBtn {{
    background-color: {p['surface_high']};
    color: {p['text']};
    border: 1px solid {p['border']};
    border-radius: 12px;
    min-height: 24px;
    max-height: 24px;
    padding: 0px 10px;
    font-size: 11.5px;
    font-weight: 600;
}}

QPushButton#compactPillBtn:hover {{
    background-color: {p['surface_highest']};
}}

/* Pill toggles (Bold/Italic/CAPS & Speaker flags) */
QPushButton#iosPillSolid {{
    background-color: {p['surface_high']};
    color: {p['text_muted']};
    border: 1px solid {p['border']};
    border-radius: 12px;
    min-height: 24px;
    max-height: 24px;
    padding: 0px 11px;
    font-size: 12px;
    font-weight: 600;
}}

QPushButton#iosPillSolid:checked {{
    background-color: {p['primary']};
    color: #FFFFFF;
    border-color: {p['primary']};
}}

QPushButton#iosPillTint {{
    background-color: {p['surface_high']};
    color: {p['text_muted']};
    border: 1px solid {p['border']};
    border-radius: 12px;
    min-height: 24px;
    max-height: 24px;
    padding: 0px 10px;
    font-size: 11.5px;
    font-weight: 600;
}}

QPushButton#iosPillTint:checked {{
    background-color: {p['primary_container']};
    color: {p['on_primary_container']};
    border-color: {p['primary']};
}}

/* Color swatch chips */
QPushButton#iosColorChip {{
    background-color: {p['surface_high']};
    color: {p['text']};
    border: 1px solid {p['border']};
    border-radius: 12px;
    min-height: 24px;
    max-height: 24px;
    padding: 0px 9px;
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 11px;
    font-weight: 500;
}}

QPushButton#iosColorChip:hover {{
    background-color: {p['surface_highest']};
    border-color: {p['border_strong']};
}}

/* Segmented bars */
QFrame#iosSegmentBar {{
    background-color: {p['surface_container']};
    border: 1px solid {p['border']};
    border-radius: 16px;
    min-height: 32px;
    max-height: 32px;
}}

QFrame#iosSegmentCompact {{
    background-color: {p['surface_container']};
    border: 1px solid {p['border']};
    border-radius: 13px;
    min-height: 26px;
    max-height: 26px;
}}

QPushButton#iosSegBtn {{
    background-color: transparent;
    color: {p['text_muted']};
    border: none;
    border-radius: 13px;
    min-height: 26px;
    max-height: 26px;
    padding: 0px 8px;
    font-size: 12px;
    font-weight: 600;
}}

QPushButton#iosSegBtn:checked {{
    background-color: {p['surface_highest']};
    color: {p['text']};
}}

QPushButton#iosSegBtn:hover:!checked {{
    color: {p['text']};
}}

QPushButton#iosSegBtnCompact {{
    background-color: transparent;
    color: {p['text_muted']};
    border: none;
    border-radius: 10px;
    min-height: 20px;
    max-height: 20px;
    padding: 0px 10px;
    font-size: 11.5px;
    font-weight: 600;
}}

QPushButton#iosSegBtnCompact:checked {{
    background-color: {p['surface_highest']};
    color: {p['text']};
}}

/* Steppers */
QFrame#iosStepper {{
    background-color: {p['surface_high']};
    border: 1px solid {p['border']};
    border-radius: 15px;
    min-height: 30px;
    max-height: 30px;
}}

QPushButton#stepperBtn {{
    background-color: {p['surface_highest']};
    color: {p['text']};
    border: none;
    border-radius: 11px;
    min-width: 22px;
    max-width: 22px;
    min-height: 22px;
    max-height: 22px;
    padding: 0px;
    font-size: 14px;
    font-weight: 700;
}}

QPushButton#stepperBtn:hover {{
    background-color: {p['primary']};
    color: #FFFFFF;
}}

QLabel#stepperVal {{
    font-family: "Cascadia Mono", "Consolas", monospace;
    color: {p['text']};
    font-size: 12px;
    font-weight: 500;
}}

/* Inputs, Combos, SpinBoxes, Live Log */
QComboBox {{
    background-color: {p['surface_high']};
    color: {p['text']};
    border: 1px solid {p['border']};
    border-radius: 11px;
    min-height: 24px;
    padding: 2px 10px;
    font-size: 12px;
    font-weight: 500;
}}

QComboBox:hover {{
    border-color: {p['border_strong']};
}}

QComboBox::drop-down {{
    border: none;
    width: 18px;
}}

QComboBox QAbstractItemView {{
    background-color: {p['menu_bg']};
    color: {p['text']};
    border: 1px solid {p['border_strong']};
    border-radius: 12px;
    padding: 4px;
    selection-background-color: {p['primary']};
    selection-color: #FFFFFF;
}}

QSpinBox, QDoubleSpinBox {{
    background-color: {p['surface_high']};
    color: {p['text']};
    border: 1px solid {p['border']};
    border-radius: 11px;
    min-height: 24px;
    padding: 2px 8px;
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 11.5px;
}}

QSpinBox::up-button, QSpinBox::down-button,
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
    background-color: transparent;
    border: none;
    width: 14px;
}}

QSpinBox:hover, QDoubleSpinBox:hover {{
    border-color: {p['border_strong']};
}}

QLineEdit, QPlainTextEdit, QTextEdit {{
    background-color: {p['input_bg']};
    color: {p['text']};
    border: 1px solid {p['border']};
    border-radius: 12px;
    padding: 7px 10px;
    selection-background-color: {p['primary']};
    selection-color: #FFFFFF;
}}

QPlainTextEdit#iosMonoEdit, QTextEdit#iosLiveLog, QTextEdit#logView {{
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 11.5px;
}}

QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus {{
    border-color: {p['primary']};
}}

/* Sliders */
QSlider::groove:horizontal {{
    height: 4px;
    background: {p['groove']};
    border-radius: 2px;
}}

QSlider::sub-page:horizontal {{
    background: {p['primary']};
    border-radius: 2px;
}}

QSlider::handle:horizontal {{
    background: {p['primary']};
    border: 2px solid {p['handle']};
    width: 14px;
    height: 14px;
    margin: -6px 0;
    border-radius: 8px;
}}

/* Context Menus */
QMenu {{
    background-color: {p['menu_bg']};
    color: {p['text']};
    border: 1px solid {p['border_strong']};
    border-radius: 14px;
    padding: 6px;
}}

QMenu::item {{
    padding: 6px 18px 6px 12px;
    border-radius: 8px;
}}

QMenu::item:selected {{
    background-color: {p['primary']};
    color: #FFFFFF;
}}

QMenu::separator {{
    height: 1px;
    background: {p['border']};
    margin: 5px 8px;
}}

/* Slim Scrollbar */
QScrollBar:vertical {{
    background: transparent;
    width: 6px;
    margin: 4px 1px 4px 0;
}}

QScrollBar::handle:vertical {{
    background: {p['border_strong']};
    border-radius: 3px;
    min-height: 24px;
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}
"""
