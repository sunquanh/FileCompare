"""设计系统：明暗两套调色板 + 全局 QSS。

所有颜色都收在调色板字典里，QSS 与自绘控件（开关、进度环）读同一份，
切换主题时只需换字典并重设样式表。
"""
from __future__ import annotations

from string import Template

LIGHT = {
    "bg": "#F1F3F8", "bg_soft": "#E9EDF5", "sidebar": "#FFFFFF",
    "card": "#FFFFFF", "card_hover": "#F8FAFE", "card_inset": "#F3F5FA",
    "input": "#FFFFFF", "border": "#D9DFEA", "border_soft": "#E6EAF2",
    "border_strong": "#BFC8D8",
    "text": "#121724", "text_dim": "#556074", "muted": "#8791A5",
    "faint": "#AAB2C3", "on_accent": "#FFFFFF",
    "accent": "#3D5BF0", "accent_hover": "#2F4CDD", "accent_pressed": "#2740C2",
    "accent_dim": "#E6ECFE", "accent_soft": "#F0F3FF",
    "green": "#0E9F6E", "green_dim": "#E1F5EC",
    "amber": "#B8770F", "amber_dim": "#FBF0D9",
    "red": "#D93A45", "red_hover": "#C22F3A", "red_dim": "#FCE8EA",
    "violet": "#7357E8", "violet_dim": "#EEEAFE",
    "blue": "#2C7BD6", "blue_dim": "#E3F0FC",
    "pink": "#C43A87", "pink_dim": "#FBE7F2",
    "teal": "#0D9488", "teal_dim": "#DDF4F1",
    "orange": "#C25A0E", "orange_dim": "#FDECDD",
    "cyan": "#0B7FA5", "cyan_dim": "#E1F2F9",
    "track_off": "#C8D0DE", "knob_off": "#FFFFFF", "knob_on": "#FFFFFF",
    "scroll": "#C9D1DE", "scroll_hover": "#AEB8C8",
    "keep_bg": "#E1F5EC", "keep_border": "#A9DFC6",
    "chip_bg": "#F1F4F9", "chip_border": "#E3E8F1",
    "nav_hover": "#F2F4FA", "nav_active": "#E9EEFE",
    "status_bg": "#F8FAFD", "toast_bg": "#FFFFFF", "toast_border": "#DCE2EC",
    "log_bg": "#FFFFFF", "log_bar": "#F5F7FB", "selection": "#D9E4FF",
    "darkroom": "#181B22", "dock_bg": "rgba(24, 28, 38, 224)",
    "dock_border": "rgba(255, 255, 255, 34)", "dock_text": "#E9EDF6",
    "dock_hover": "rgba(255, 255, 255, 24)",
}

DARK = {
    "bg": "#0A0D14", "bg_soft": "#0E121A", "sidebar": "#0D1119",
    "card": "#141A25", "card_hover": "#192130", "card_inset": "#10151F",
    "input": "#0F141E", "border": "#232C3D", "border_soft": "#1A2231",
    "border_strong": "#303B50",
    "text": "#E9EDF6", "text_dim": "#9AA5BB", "muted": "#6E7A92",
    "faint": "#4E596E", "on_accent": "#FFFFFF",
    "accent": "#6C8CFF", "accent_hover": "#839EFF", "accent_pressed": "#5A78E8",
    "accent_dim": "#1E2744", "accent_soft": "#171F36",
    "green": "#3DDC97", "green_dim": "#12291F",
    "amber": "#F5B544", "amber_dim": "#2B2414",
    "red": "#F0565E", "red_hover": "#F76C74", "red_dim": "#2C171C",
    "violet": "#A78BFA", "violet_dim": "#241E38",
    "blue": "#5B9DF9", "blue_dim": "#16243C",
    "pink": "#F472B6", "pink_dim": "#2A1524",
    "teal": "#2DD4BF", "teal_dim": "#0F2A2A",
    "orange": "#FB923C", "orange_dim": "#2B2116",
    "cyan": "#38BDF8", "cyan_dim": "#12263A",
    "track_off": "#2A3345", "knob_off": "#C3CCDD", "knob_on": "#FFFFFF",
    "scroll": "#27324A", "scroll_hover": "#33415E",
    "keep_bg": "#10261C", "keep_border": "#245039",
    "chip_bg": "#1A2232", "chip_border": "#232D40",
    "nav_hover": "#161E2D", "nav_active": "#1A2440",
    "status_bg": "#0F1420", "toast_bg": "#171E2B", "toast_border": "#2B3549",
    "log_bg": "#0D121A", "log_bar": "#111723", "selection": "#2A3655",
    "darkroom": "#11141B", "dock_bg": "rgba(22, 27, 38, 232)",
    "dock_border": "rgba(255, 255, 255, 28)", "dock_text": "#E9EDF6",
    "dock_hover": "rgba(255, 255, 255, 22)",
}

PALETTES = {"dark": DARK, "light": LIGHT}
# 兼容旧设置文件里的 "day"
_ALIASES = {"day": "light", "dark": "dark", "light": "light"}

_current_name = "dark"
_current = dict(DARK)

UI_FONT = '"Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI", "PingFang SC", sans-serif'
MONO_FONT = '"Cascadia Mono", "Consolas", "JetBrains Mono", monospace'


def normalize_name(name: str) -> str:
    return _ALIASES.get(str(name or "").lower(), "dark")


def palette(name: str | None = None) -> dict:
    if name is None:
        return _current
    return PALETTES[normalize_name(name)]


def set_palette(name: str) -> dict:
    global _current_name, _current
    _current_name = normalize_name(name)
    _current = PALETTES[_current_name]
    return _current


def current_name() -> str:
    return _current_name


def qcolor(key: str, name: str | None = None):
    from PySide6.QtGui import QColor
    return QColor(palette(name)[key])


_QSS = Template("""
* { outline: none; }
QWidget { color: $text; font-family: $ui_font; font-size: 13px; }
QMainWindow, QDialog, QWidget#root { background: $bg; }
QWidget#page { background: $bg; }

/* ---------- 侧栏 ---------- */
QFrame#sidebar { background: $sidebar; border-right: 1px solid $border_soft; }
QLabel#brandName { font-size: 17px; font-weight: 700; color: $text; }
QLabel#brandSub { font-size: 11px; color: $muted; }
QLabel#navGroup { font-size: 11px; font-weight: 700; color: $faint; letter-spacing: 2px; padding: 14px 24px 6px 24px; }
QPushButton#navItem {
    text-align: left; padding: 9px 12px; margin: 1px 12px; border-radius: 9px;
    border: none; background: transparent; color: $text_dim; font-size: 13px;
}
QPushButton#navItem:hover { background: $nav_hover; color: $text; }
QPushButton#navItem[active="true"] { background: $nav_active; color: $accent; font-weight: 600; border-left: 3px solid $accent; padding-left: 9px; }
QPushButton#recentItem { text-align: left; padding: 7px 12px; margin: 0 12px; border-radius: 8px;
    border: none; background: transparent; color: $muted; font-size: 12px; }
QPushButton#recentItem:hover { background: $nav_hover; color: $text; }
QFrame#statusCard { background: $status_bg; border: 1px solid $border_soft; border-radius: 11px; }
QFrame#brandDivider { background: $border_soft; max-height: 1px; min-height: 1px; }
QFrame#actionBar { background: $bg_soft; border-top: 1px solid $border_soft; }

/* ---------- 卡片与文字 ---------- */
QFrame#card { background: $card; border: 1px solid $border_soft; border-radius: 16px; }
QFrame#cardHover { background: $card; border: 1px solid $border; border-radius: 16px; }
QFrame#card[drop="true"] { background: $accent_soft; border: 1px dashed $accent; }
QFrame#inset { background: $card_inset; border: 1px solid $border_soft; border-radius: 10px; }
QFrame#floatingDock {
    background: $dock_bg; border: 1px solid $dock_border; border-radius: 22px;
}
QFrame#floatingPop {
    background: $dock_bg; border: 1px solid $dock_border; border-radius: 16px;
}
QPushButton#dockBtn {
    background: transparent; color: $dock_text; border: none;
    border-radius: 14px; padding: 0; font-size: 12px; font-weight: 500;
}
QPushButton#dockBtn:hover { background: $dock_hover; }
QPushButton#dockBtn:checked { background: $accent; color: #FFFFFF; }
QPushButton#dockBtn:disabled { color: $muted; background: transparent; }
QPushButton#dockPrimary {
    background: $accent; color: #FFFFFF; border: none;
    border-radius: 16px; padding: 0 16px; font-size: 12px; font-weight: 600;
}
QPushButton#dockPrimary:hover { background: $accent_hover; }
QPushButton#dockPrimary:disabled { background: $track_off; color: $muted; }
QFrame#tileSwitch {
    background: $card_inset; border: 1px solid $border_soft; border-radius: 13px;
}
QFrame#tileSwitch:hover { border-color: $border_strong; background: $card_hover; }
QFrame#tileSwitch[active="true"] {
    background: $accent_soft; border: 1.5px solid $accent;
}
QFrame#methodTile {
    background: $card_inset; border: 1px solid $border_soft; border-radius: 12px;
}
QFrame#methodTile:hover { border-color: $border_strong; }
QFrame#methodTile[active="true"] {
    background: $accent_dim; border: 1.5px solid $accent;
}
QFrame#darkroomFrame {
    background: $darkroom; border: none; border-radius: 0px;
}
QFrame#divider { background: $border_soft; max-height: 1px; min-height: 1px; }
QFrame#boxChip { background: $chip_bg; border: 1px solid $chip_border; border-radius: 9px; }
QFrame#boxChip:hover { border-color: $border_strong; }
QLabel#h1 { font-size: 24px; font-weight: 700; color: $text; }
QLabel#h2 { font-size: 15px; font-weight: 700; color: $text; }
QLabel#h3 { font-size: 13px; font-weight: 600; color: $text; }
QLabel#fileName { font-size: 13px; font-weight: 600; color: $text; }
QLabel#subtitle { font-size: 13px; color: $text_dim; }
QLabel#body { font-size: 13px; color: $text; }
QLabel#dim { font-size: 13px; color: $text_dim; }
QLabel#muted { font-size: 12px; color: $muted; }
QLabel#faint { font-size: 11px; color: $faint; }
QLabel#fieldLabel { font-size: 12px; color: $text_dim; }
QLabel#rowTitle { font-size: 13px; font-weight: 600; color: $text; }
QLabel#rowDesc { font-size: 12px; color: $muted; }
QLabel[tone="green"] { color: $green; }
QLabel[tone="amber"] { color: $amber; }
QLabel[tone="red"] { color: $red; }
QLabel[tone="accent"] { color: $accent; }
QLabel[tone="violet"] { color: $violet; }
QLabel[tone="muted"] { color: $muted; }
QLabel[tone="faint"] { color: $faint; }

/* ---------- 输入 ---------- */
QLineEdit {
    background: $input; color: $text; border: 1px solid $border; border-radius: 9px;
    padding: 8px 10px; font-size: 13px; selection-background-color: $accent;
    selection-color: #FFFFFF;
}
QLineEdit:hover { border-color: $border_strong; }
QLineEdit:focus { border: 1px solid $accent; }
QLineEdit[state="ok"] { border-color: $keep_border; }
QLineEdit[state="bad"] { border-color: $red; }
QLineEdit:disabled { color: $faint; background: $card_inset; border-color: $border_soft; }
QLineEdit#search { padding-left: 32px; }
QLineEdit#small { padding: 5px 8px; font-size: 12px; }

/* ---------- 按钮 ---------- */
QPushButton {
    background: transparent; color: $text_dim; border: 1px solid transparent;
    border-radius: 9px; padding: 8px 14px; font-size: 13px;
}
QPushButton[compact="true"] {
    padding: 3px 9px; font-size: 12px; border-radius: 7px;
}
QPushButton[kind="primary"] { background: $accent; color: $on_accent; font-weight: 600; border: 1px solid $accent; }
QPushButton[kind="primary"]:hover { background: $accent_hover; border-color: $accent_hover; }
QPushButton[kind="primary"]:pressed { background: $accent_pressed; }
QPushButton[kind="secondary"] { background: $card; color: $text; border: 1px solid $border; }
QPushButton[kind="secondary"]:hover { background: $card_hover; border-color: $border_strong; }
QPushButton[kind="ghost"] { background: transparent; color: $text_dim; border: 1px solid transparent; }
QPushButton[kind="ghost"]:hover { background: $nav_hover; color: $text; }
QPushButton[kind="soft"] { background: $accent_dim; color: $accent; border: 1px solid transparent; }
QPushButton[kind="soft"]:hover { background: $accent_soft; border-color: $accent_dim; }
QPushButton[kind="danger"] { background: $red; color: #FFFFFF; font-weight: 600; border: 1px solid $red; }
QPushButton[kind="danger"]:hover { background: $red_hover; border-color: $red_hover; }
QPushButton[kind="danger"]:pressed { background: $red_hover; }
QPushButton[kind="dangerSoft"] { background: $red_dim; color: $red; border: 1px solid transparent; }
QPushButton[kind="dangerSoft"]:hover { border-color: $red; }
QPushButton[kind="success"] { background: $green_dim; color: $green; border: 1px solid $keep_border; }
QPushButton[kind="success"]:hover { border-color: $green; }
QPushButton:disabled { background: $card_inset; color: $faint; border: 1px solid $border_soft; }
QPushButton[kind="ghost"]:disabled { background: transparent; border: 1px solid transparent; color: $faint; }
QPushButton[kind="secondary"]:pressed { background: $bg_soft; }
QPushButton#toolBtn { background: transparent; border: 1px solid transparent; border-radius: 8px;
    padding: 0; color: $text_dim; font-size: 12px; font-weight: 500; }
QPushButton#toolBtn:hover { background: $nav_hover; color: $text; }
QPushButton#toolBtn:checked { background: $accent_dim; color: $accent; }
QPushButton#toolBtn:disabled { background: transparent; color: $faint; }
QPushButton#linkBtn { background: transparent; border: none; color: $muted; padding: 4px 6px; font-size: 12px; }
QPushButton#linkBtn:hover { color: $text; }

/* ---------- 滚动条 / 滚动区 ---------- */
QScrollArea { border: none; background: transparent; }
QScrollArea > QWidget > QWidget { background: transparent; }
QScrollBar:vertical { width: 10px; background: transparent; margin: 2px; }
QScrollBar::handle:vertical { background: $scroll; border-radius: 4px; min-height: 36px; }
QScrollBar::handle:vertical:hover { background: $scroll_hover; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QScrollBar:horizontal { height: 10px; background: transparent; margin: 2px; }
QScrollBar::handle:horizontal { background: $scroll; border-radius: 4px; min-width: 36px; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }

/* ---------- 分段选择 ---------- */
QFrame#segTrack { background: $chip_bg; border-radius: 10px; }
QPushButton#segBtn { background: transparent; border: none; border-radius: 8px;
    padding: 6px 15px; color: $text_dim; font-size: 12px; min-height: 16px; }
QPushButton#segBtn:hover { color: $text; background: $nav_hover; }
QPushButton#segBtn:checked { background: $accent; color: $on_accent; font-weight: 600; }
QPushButton#segBtn:checked:hover { background: $accent_hover; }
QPushButton#segBtn:disabled { color: $faint; background: transparent; }

/* ---------- 菜单 / 提示 ---------- */
QMenu { background: $card; border: 1px solid $border; border-radius: 10px; padding: 6px; }
QMenu::item { padding: 7px 16px 7px 12px; border-radius: 6px; color: $text; font-size: 13px; }
QMenu::item:selected { background: $nav_hover; }
QMenu::item:disabled { color: $faint; }
QMenu::separator { height: 1px; background: $border_soft; margin: 5px 8px; }
QMenu::indicator { width: 14px; height: 14px; }
QToolTip { background: $toast_bg; color: $text; border: 1px solid $toast_border; padding: 5px 8px; font-size: 12px; }

/* ---------- 日志 ---------- */
QPlainTextEdit#logView {
    background: $log_bg; color: $text_dim; border: none; border-radius: 0;
    font-family: $mono_font; font-size: 12px; padding: 10px 14px;
    selection-background-color: $selection;
}
QFrame#logBar { background: $log_bar; border-top-left-radius: 12px; border-top-right-radius: 12px; }
QFrame#logPanel { background: $log_bg; border: 1px solid $border; border-radius: 12px; }

/* ---------- 对话框 ---------- */
QFrame#dialogCard { background: $card; border: 1px solid $border; border-radius: 16px; }
QFrame#dialogIcon { border-radius: 22px; }
QLabel#dialogTitle { font-size: 16px; font-weight: 700; color: $text; }
QLabel#dialogMsg { font-size: 13px; color: $text_dim; }
QLabel#dialogNote { font-size: 12px; color: $muted; }
QFrame#dimOverlay { background: rgba(0, 0, 0, 0.45); }

/* ---------- 表格类列表 ---------- */
QListWidget { background: transparent; border: none; }
QListWidget::item { border: none; }
""")


def build_qss() -> str:
    p = dict(_current)
    p["ui_font"] = UI_FONT
    p["mono_font"] = MONO_FONT
    return _QSS.substitute(p)
