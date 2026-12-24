"""通用控件：卡片、开关、分段选择、标签、路径卡片、提示条、空态、进度环。"""
from __future__ import annotations

import os
from typing import Callable, Iterable

from PySide6.QtCore import (QEasingCurve, QEvent, QPoint, QPropertyAnimation,
                            QRectF, QSize, Qt, QTimer, QVariantAnimation, Signal)
from PySide6.QtGui import (QBrush, QColor, QFont, QFontMetrics, QPainter,
                           QPainterPath, QPen, QPixmap)
from PySide6.QtWidgets import (QAbstractButton, QFrame, QGraphicsDropShadowEffect,
                               QHBoxLayout, QLabel, QLineEdit, QPushButton,
                               QSizePolicy, QVBoxLayout, QWidget)

from . import icons, theme


# ---------------------------------------------------------------- 小工具
def make_label(text: str = "", role: str = "body", parent=None,
               wrap: bool = False) -> QLabel:
    """按设计系统角色创建标签：h1 / h2 / h3 / subtitle / body / dim / muted / faint。"""
    lab = QLabel(text, parent)
    lab.setObjectName(role)
    if wrap:
        lab.setWordWrap(True)
    return lab


def make_divider(parent=None, vertical: bool = False) -> QFrame:
    line = QFrame(parent)
    line.setObjectName("divider")
    if vertical:
        line.setFixedWidth(1)
        line.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
    else:
        line.setFixedHeight(1)
        line.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    return line


class ElidedLabel(QLabel):
    """按可用宽度自动省略中间部分的单行标签（文件名、状态等）。"""

    def __init__(self, text: str = "", role: str = "body", parent=None):
        super().__init__(parent)
        self._full = str(text or "")
        self.setObjectName(role)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(24)
        self._apply()

    def set_full_text(self, text: str) -> None:
        self._full = str(text or "")
        self.setToolTip(self._full if len(self._full) > 24 else "")
        self._apply()

    def full_text(self) -> str:
        return self._full

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        self._apply()

    def _apply(self) -> None:
        fm = self.fontMetrics()
        width = max(24, self.width() - 2)
        super().setText(fm.elidedText(self._full, Qt.TextElideMode.ElideMiddle, width))


def _repolish(widget: QWidget) -> None:
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()


def add_shadow(widget: QWidget, blur: int = 28, dy: int = 8, alpha: int = 38) -> None:
    """给浮层（弹窗、提示条）加柔和投影；普通列表卡片不加，省性能。"""
    effect = QGraphicsDropShadowEffect(widget)
    effect.setBlurRadius(blur)
    effect.setOffset(0, dy)
    effect.setColor(QColor(0, 0, 0, alpha))
    widget.setGraphicsEffect(effect)


# ---------------------------------------------------------------- 图标
class IconLabel(QLabel):
    """按调色板颜色渲染 SVG 图标；切主题时调 refresh()。"""

    def __init__(self, name: str, color: str = "text_dim", size: int = 18,
                 parent=None):
        super().__init__(parent)
        self._name = name
        self._size = size
        self._color_key = color
        self._color_hex = theme.palette()[color]
        self.setFixedSize(size, size)
        self._render()

    def _render(self) -> None:
        dpr = max(1.0, float(self.devicePixelRatioF() or 1.0))
        pix = icons.icon_pixmap(self._name, self._color_hex, self._size, round(dpr, 1))
        self.setPixmap(pix)

    def set_color(self, color: str) -> None:
        self._color_key = color
        self._color_hex = theme.palette()[color]
        self._render()

    def set_icon(self, name: str) -> None:
        self._name = name
        self._render()

    def refresh(self) -> None:
        self._color_hex = theme.palette()[self._color_key]
        self._render()


class IconBubble(QFrame):
    """圆角方块底 + 居中图标（检测项、路径卡片、提示用）。"""

    def __init__(self, icon: str, color: str = "accent", dim: str = "accent_dim",
                 size: int = 40, icon_size: int = 19, parent=None):
        super().__init__(parent)
        self._icon = icon
        self._color = color
        self._dim = dim
        self._size = size
        self._icon_size = icon_size
        self._radius = max(8, int(size * 0.28))
        self.setFixedSize(size, size)

    def paintEvent(self, event):  # noqa: N802
        p = theme.palette()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(p.get(self._dim, p["accent_dim"])))
        painter.drawRoundedRect(QRectF(0, 0, self.width(), self.height()),
                                self._radius, self._radius)
        dpr = round(max(1.0, float(self.devicePixelRatioF() or 1.0)), 1)
        pix = icons.icon_pixmap(self._icon, p.get(self._color, p["accent"]),
                                self._icon_size, dpr)
        x = (self.width() - self._icon_size) / 2
        y = (self.height() - self._icon_size) / 2
        painter.drawPixmap(int(round(x)), int(round(y)), pix)
        painter.end()


# ---------------------------------------------------------------- 开关
class ToggleSwitch(QAbstractButton):
    """自绘胶囊开关：开=强调色底，关=灰底，拨动带短动画。"""

    def __init__(self, checked: bool = False, parent=None, command: Callable | None = None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(bool(checked))
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(42, 24)
        self._pos = 1.0 if checked else 0.0
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(140)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_anim)
        self.toggled.connect(self._on_toggled)
        self._command = command
        if command is not None:
            self.toggled.connect(lambda v: command(bool(v)))

    def _on_toggled(self, checked: bool) -> None:
        self._anim.stop()
        self._anim.setStartValue(float(self._pos))
        self._anim.setEndValue(1.0 if checked else 0.0)
        self._anim.start()

    def _on_anim(self, value) -> None:
        try:
            self._pos = float(value)
        except (TypeError, ValueError):
            return
        self.update()

    def set_value(self, checked: bool) -> None:
        """静默设值（不触发 command）。"""
        self.blockSignals(True)
        self.setChecked(bool(checked))
        self.blockSignals(False)
        self._anim.stop()
        self._pos = 1.0 if checked else 0.0
        self.update()

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(42, 24)

    def paintEvent(self, event):  # noqa: N802
        p = theme.palette()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        r = h / 2
        off = QColor(p["track_off"])
        on = QColor(p["accent"])
        if not self.isEnabled():
            off.setAlpha(110)
            on.setAlpha(110)
        track = QColor(
            int(off.red() + (on.red() - off.red()) * self._pos),
            int(off.green() + (on.green() - off.green()) * self._pos),
            int(off.blue() + (on.blue() - off.blue()) * self._pos),
        )
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(track)
        painter.drawRoundedRect(QRectF(0, 0, w, h), r, r)
        knob_r = r - 3
        cx = 3 + knob_r + self._pos * (w - 6 - 2 * knob_r)
        painter.setBrush(QColor(p["knob_off"] if self._pos < 0.5 else p["knob_on"]))
        if not self.isEnabled():
            painter.setBrush(QColor(p["knob_off"]))
        painter.drawEllipse(QRectF(cx - knob_r, h / 2 - knob_r, knob_r * 2, knob_r * 2))
        painter.end()


# ---------------------------------------------------------------- 分段选择
class Segmented(QFrame):
    """一组互斥选项的胶囊分段控件；值可以是任意 Python 对象。"""

    changed = Signal(object)

    def __init__(self, options: Iterable[tuple], value=None, parent=None,
                 compact: bool = False, command: Callable | None = None):
        super().__init__(parent)
        self.setObjectName("segTrack")
        self._options = list(options)
        self._value = self._options[0][0] if self._options else None
        self._buttons: list[tuple[QPushButton, object]] = []
        self._command = command
        lay = QHBoxLayout(self)
        lay.setContentsMargins(3, 3, 3, 3)
        lay.setSpacing(2)
        pad = "4px 10px" if compact else "6px 15px"
        for opt_value, label in self._options:
            btn = QPushButton(str(label), self)
            btn.setObjectName("segBtn")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(f"padding: {pad};")
            btn.clicked.connect(lambda _=False, v=opt_value: self._pick(v, True))
            lay.addWidget(btn)
            self._buttons.append((btn, opt_value))
        self.set_value(value if value is not None else self._value)

    def value(self):
        return self._value

    def set_value(self, value) -> None:
        found = False
        for btn, v in self._buttons:
            hit = (v == value)
            if hit:
                found = True
            btn.setChecked(hit)
        if found:
            self._value = value

    def set_enabled(self, enabled: bool) -> None:
        for btn, _ in self._buttons:
            btn.setEnabled(enabled)

    def _pick(self, value, emit: bool) -> None:
        if value == self._value and emit:
            # 点已选中的项时保持选中状态
            for btn, v in self._buttons:
                btn.setChecked(v == value)
            return
        self._value = value
        for btn, v in self._buttons:
            btn.setChecked(v == value)
        if emit:
            self.changed.emit(value)
            if self._command is not None:
                self._command(value)


# ---------------------------------------------------------------- 按钮
class Button(QPushButton):
    """带图标与语义色的按钮；禁用/切主题时自动换图标颜色。"""

    def __init__(self, text: str = "", kind: str = "secondary", icon: str | None = None,
                 parent=None, height: int | None = None, icon_size: int = 16,
                 command: Callable | None = None, tooltip: str = "",
                 compact: bool | None = None):
        super().__init__(text, parent)
        self._kind = kind
        self._icon_name = icon
        self._icon_size = icon_size
        self.setProperty("kind", kind)
        use_compact = bool(compact) if compact is not None else (
            height is not None and height <= 30)
        if use_compact:
            self.setProperty("compact", True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        if height:
            self.setFixedHeight(height)
        if tooltip:
            self.setToolTip(tooltip)
        if command is not None:
            self.clicked.connect(lambda _=False: command())
        self._sync_icon()

    def _icon_color(self) -> str:
        p = theme.palette()
        if not self.isEnabled():
            return p["faint"]
        if self._kind in ("primary", "danger"):
            return p["on_accent"]
        if self._kind == "soft":
            return p["accent"]
        if self._kind == "success":
            return p["green"]
        if self._kind == "dangerSoft":
            return p["red"]
        if self._kind == "ghost":
            return p["text_dim"]
        return p["text"]

    def _sync_icon(self) -> None:
        if not self._icon_name:
            return
        self.setIcon(icons.icon_qicon(self._icon_name, self._icon_color(),
                                      self._icon_size))
        self.setIconSize(QSize(self._icon_size, self._icon_size))

    def set_kind(self, kind: str) -> None:
        self._kind = kind
        self.setProperty("kind", kind)
        _repolish(self)
        self._sync_icon()

    def set_icon_name(self, icon: str | None) -> None:
        self._icon_name = icon
        self._sync_icon()

    def refresh_theme(self) -> None:
        self._sync_icon()

    def changeEvent(self, event):  # noqa: N802
        super().changeEvent(event)
        if event.type() == QEvent.Type.EnabledChange:
            self._sync_icon()


def link_button(text: str, command: Callable | None = None, parent=None,
                icon: str | None = None) -> QPushButton:
    """列表卡片右上角的文字操作按钮（重置 / 对比 / 打开位置）。"""
    btn = Button(text, kind="ghost", icon=icon, parent=parent, height=26,
                 icon_size=13, command=command)
    btn.setObjectName("linkBtn")
    btn.setStyleSheet("padding: 3px 7px; font-size: 12px;")
    return btn


class IconButton(QPushButton):
    """紧凑的方形图标按钮（预览工具条用）；选中时图标换成强调色。"""

    def __init__(self, icon: str, tooltip: str = "", parent=None, size: int = 32,
                 icon_size: int = 16, command: Callable | None = None,
                 checkable: bool = False):
        super().__init__(parent)
        self.setObjectName("toolBtn")
        self._icon_name = icon
        self._icon_size = icon_size
        self.setFixedSize(size, size)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(tooltip)
        self.setCheckable(bool(checkable))
        if command is not None:
            self.clicked.connect(lambda _=False: command())
        self.toggled.connect(lambda _v: self._sync())
        self._sync()

    def _sync(self) -> None:
        p = theme.palette()
        if self.isChecked():
            color = p["accent"]
        elif not self.isEnabled():
            color = p["faint"]
        else:
            color = p["text_dim"]
        self.setIcon(icons.icon_qicon(self._icon_name, color, self._icon_size))
        self.setIconSize(QSize(self._icon_size, self._icon_size))

    def set_icon_name(self, name: str) -> None:
        self._icon_name = name
        self._sync()

    def refresh_theme(self) -> None:
        self._sync()

    def changeEvent(self, event):  # noqa: N802
        super().changeEvent(event)
        if event.type() == QEvent.Type.EnabledChange:
            self._sync()


# ---------------------------------------------------------------- 卡片
class Card(QFrame):
    """圆角卡片：内容放进 `self.body`（QVBoxLayout）。"""

    def __init__(self, parent=None, padding: int = 18, spacing: int = 0):
        super().__init__(parent)
        self.setObjectName("card")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(padding, padding, padding, padding)
        outer.setSpacing(0)
        self.body = QVBoxLayout()
        self.body.setContentsMargins(0, 0, 0, 0)
        self.body.setSpacing(spacing)
        outer.addLayout(self.body)


def section_header(title: str, icon: str = "layers", desc: str = "",
                   parent=None) -> QWidget:
    """卡片小标题：强调色图标 + 粗体标题（+ 可选说明）。"""
    box = QWidget(parent)
    lay = QVBoxLayout(box)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(4)
    row = QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(7)
    row.addWidget(IconLabel(icon, "accent", 16))
    row.addWidget(make_label(title, "h2"))
    row.addStretch(1)
    lay.addLayout(row)
    if desc:
        lay.addWidget(make_label(desc, "muted", wrap=True))
    return box


# ---------------------------------------------------------------- 标签 / 徽标
class Chip(QWidget):
    """胶囊标签：图标 + 文本，按语义色着色。"""

    def __init__(self, text: str, icon: str | None = None, color: str = "text_dim",
                 bg: str | None = None, parent=None, height: int = 28,
                 font_size: int = 12):
        super().__init__(parent)
        self._text = text
        self._icon = icon
        self._color = color
        self._bg = bg
        self._height = height
        self._font_size = font_size
        self.setFixedHeight(height)
        self._recalc()

    def _recalc(self) -> None:
        font = QFont()
        font.setPixelSize(self._font_size)
        font.setWeight(QFont.Weight.DemiBold)
        fm = QFontMetrics(font)
        w = fm.horizontalAdvance(self._text) + 22
        if self._icon:
            w += 18
        self.setFixedWidth(w)

    def set_text(self, text: str) -> None:
        self._text = text
        self._recalc()
        self.updateGeometry()
        self.update()

    def paintEvent(self, event):  # noqa: N802
        p = theme.palette()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        color = QColor(p.get(self._color, p["text_dim"]))
        bg = QColor(p.get(self._bg, p["chip_bg"])) if self._bg else QColor(p["chip_bg"])
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(bg)
        r = self.height() / 2
        painter.drawRoundedRect(QRectF(0, 0, self.width(), self.height()), r, r)
        x = 11
        if self._icon:
            dpr = round(max(1.0, float(self.devicePixelRatioF() or 1.0)), 1)
            pix = icons.icon_pixmap(self._icon, color.name(), 13, dpr)
            painter.drawPixmap(x, (self.height() - 13) // 2, pix)
            x += 18
        font = QFont(self.font())
        font.setPixelSize(self._font_size)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        painter.setPen(color)
        painter.drawText(QRectF(x, 0, self.width() - x - 4, self.height()),
                         Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                         self._text)
        painter.end()


# ---------------------------------------------------------------- 输入
class SearchBox(QLineEdit):
    """带放大镜图标的搜索框。"""

    def __init__(self, placeholder: str = "搜索文件名…", width: int = 220, parent=None):
        super().__init__(parent)
        self.setObjectName("search")
        self.setPlaceholderText(placeholder)
        self.setClearButtonEnabled(True)
        if width:
            self.setFixedWidth(width)
        self._action = self.addAction(
            icons.icon_qicon("search", theme.palette()["muted"], 15),
            QLineEdit.ActionPosition.LeadingPosition)
        self.setStyleSheet("padding-left: 30px;")
        self._icon = IconLabel("search", "muted", 15, self)
        self._icon.move(10, 0)
        self._icon.show()

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        self._icon.move(10, (self.height() - 15) // 2)

    def refresh_theme(self) -> None:
        self._icon.refresh()


class PathCard(QFrame):
    """「选择文件夹/照片」路径卡片：图标气泡 + 标题 + 输入框 + 浏览按钮。

    支持把文件夹/文件直接拖到卡片上；输入框可按状态着色（目录存在/不存在）。
    """

    submitted = Signal()
    browse_clicked = Signal()
    dropped = Signal(str)

    def __init__(self, title: str, hint: str, button_text: str = "选择文件夹",
                 icon: str = "folder", placeholder: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.setAcceptDrops(True)
        self._default_hint = hint
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 16, 16, 16)
        row = QHBoxLayout()
        row.setSpacing(13)
        row.addWidget(IconBubble(icon, "accent", "accent_dim", 42, 20),
                      alignment=Qt.AlignmentFlag.AlignTop)
        col = QVBoxLayout()
        col.setSpacing(4)
        self._label = make_label(title, "fieldLabel")
        col.addWidget(self._label)
        self.edit = QLineEdit()
        self.edit.setPlaceholderText(placeholder)
        self.edit.setMinimumHeight(38)
        self.edit.returnPressed.connect(self.submitted.emit)
        col.addWidget(self.edit)
        self.hint_label = make_label(hint, "faint")
        col.addWidget(self.hint_label)
        row.addLayout(col, 1)
        self.button = Button(button_text, "secondary", icon=icon, height=38,
                             command=self.browse_clicked.emit)
        row.addWidget(self.button, alignment=Qt.AlignmentFlag.AlignVCenter)
        outer.addLayout(row)

    def text(self) -> str:
        return self.edit.text().strip()

    def set_text(self, value: str) -> None:
        self.edit.setText(str(value or ""))

    def set_hint(self, text: str, tone: str | None = None) -> None:
        """改提示文字；tone 为 green / red / None（默认弱化色）。"""
        self.hint_label.setText(text)
        self.hint_label.setProperty("tone", tone or "")
        self.hint_label.style().unpolish(self.hint_label)
        self.hint_label.style().polish(self.hint_label)

    def set_state(self, state: str | None) -> None:
        """输入框校验态：ok / bad / None。"""
        self.edit.setProperty("state", state or "")
        self.edit.style().unpolish(self.edit)
        self.edit.style().polish(self.edit)

    # ---- 拖放
    @staticmethod
    def _first_local(mime) -> str:
        if mime is None or not mime.hasUrls():
            return ""
        for url in mime.urls():
            if url.isLocalFile():
                return os.path.normpath(url.toLocalFile())
        return ""

    def _set_drop_glow(self, on: bool) -> None:
        self.setProperty("drop", bool(on))
        self.style().unpolish(self)
        self.style().polish(self)

    def dragEnterEvent(self, event):  # noqa: N802
        if self._first_local(event.mimeData()):
            event.acceptProposedAction()
            self._set_drop_glow(True)
        else:
            event.ignore()

    def dragLeaveEvent(self, event):  # noqa: N802
        self._set_drop_glow(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event):  # noqa: N802
        path = self._first_local(event.mimeData())
        self._set_drop_glow(False)
        if not path:
            event.ignore()
            return
        event.acceptProposedAction()
        self.set_text(path)
        self.dropped.emit(path)
        self.submitted.emit()


# ---------------------------------------------------------------- 空态 / 进度环
class EmptyState(QWidget):
    """空状态：装饰插画（同心圆 + 漂浮小图标）+ 标题 + 说明 + 可选按钮。"""

    def __init__(self, title: str, subtitle: str, button_text: str = "",
                 button_icon: str = "folder", kind: str = "default",
                 parent=None, command: Callable | None = None):
        super().__init__(parent)
        self._kind = kind
        lay = QVBoxLayout(self)
        lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.setSpacing(0)
        self.art = _EmptyArt(kind, self)
        lay.addWidget(self.art, alignment=Qt.AlignmentFlag.AlignHCenter)
        lay.addSpacing(14)
        self.title = make_label(title, "h1", parent=self)
        self.title.setStyleSheet("font-size: 18px;")
        self.title.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        lay.addWidget(self.title)
        self.subtitle = make_label(subtitle, "muted", parent=self, wrap=True)
        self.subtitle.setStyleSheet("font-size: 13px;")
        self.subtitle.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        lay.addSpacing(6)
        lay.addWidget(self.subtitle)
        if button_text:
            lay.addSpacing(20)
            btn = Button(button_text, "primary" if kind == "default" else "secondary",
                         icon=button_icon, height=40, command=command)
            btn.setMinimumWidth(150)
            lay.addWidget(btn, alignment=Qt.AlignmentFlag.AlignHCenter)

    def set_texts(self, title: str, subtitle: str) -> None:
        self.title.setText(title)
        self.subtitle.setText(subtitle)


class _EmptyArt(QWidget):
    """空态装饰画：大圆 + 环 + 中心图标 + 四周小气泡。"""

    def __init__(self, kind: str, parent=None):
        super().__init__(parent)
        self._kind = kind
        self.setFixedSize(260, 156)

    def paintEvent(self, event):  # noqa: N802
        p = theme.palette()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        cx, cy = self.width() / 2, self.height() / 2
        if self._kind == "clean":
            r = 64
            painter.setPen(QPen(QColor(p["keep_border"]), 1.2))
            painter.setBrush(QColor(p["green_dim"]))
            painter.drawEllipse(QRectF(cx - r, cy - r, r * 2, r * 2))
            dpr = round(max(1.0, float(self.devicePixelRatioF() or 1.0)), 1)
            pix = icons.icon_pixmap("check", p["green"], 40, dpr)
            painter.drawPixmap(int(cx - 20), int(cy - 20), pix)
            painter.end()
            return
        painter.setPen(QPen(QColor(p["border"]), 1.2))
        painter.setBrush(QColor(p["card"]))
        painter.drawEllipse(QRectF(cx - 52, cy - 52, 104, 104))
        painter.setPen(QPen(QColor(p["border_soft"]), 1.4))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(QRectF(cx - 38, cy - 38, 76, 76))
        dpr = round(max(1.0, float(self.devicePixelRatioF() or 1.0)), 1)
        pix = icons.icon_pixmap("layers", p["accent"], 34, dpr)
        painter.drawPixmap(int(cx - 17), int(cy - 17), pix)
        for dx, dy, ic, col in ((-92, -34, "image", p["amber"]),
                                (92, -16, "video", p["violet"]),
                                (-74, 46, "document", p["text_dim"]),
                                (80, 48, "copy", p["accent"])):
            painter.setPen(QPen(QColor(p["border_soft"]), 1))
            painter.setBrush(QColor(p["card"]))
            painter.drawEllipse(QRectF(cx + dx - 15, cy + dy - 15, 30, 30))
            small = icons.icon_pixmap(ic, col, 14, dpr)
            painter.drawPixmap(int(cx + dx - 7), int(cy + dy - 7), small)
        painter.end()


class ProgressRing(QWidget):
    """扫描进度环：平滑逼近目标值，中心显示百分比与说明。"""

    def __init__(self, parent=None, size: int = 168, caption: str = "扫描进度"):
        super().__init__(parent)
        self._size = size
        self._caption = caption
        self._value = 0.0
        self._target = 0.0
        self.setFixedSize(size, size)
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick)

    def set_target(self, value: float) -> None:
        self._target = max(0.0, min(1.0, float(value)))
        if not self._timer.isActive():
            self._timer.start()

    def reset(self) -> None:
        self._timer.stop()
        self._value = 0.0
        self._target = 0.0
        self.update()

    def _tick(self) -> None:
        self._value += (self._target - self._value) * 0.18
        if abs(self._target - self._value) < 0.001:
            self._value = self._target
            self._timer.stop()
        self.update()

    def paintEvent(self, event):  # noqa: N802
        p = theme.palette()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        size = self._size
        width = 9.0
        pad = width / 2 + 2
        rect = QRectF(pad, pad, size - 2 * pad, size - 2 * pad)
        painter.setPen(QPen(QColor(p["track_off"]), width, Qt.PenStyle.SolidLine,
                            Qt.PenCapStyle.RoundCap))
        painter.drawArc(rect, 0, 360 * 16)
        if self._value > 0.002:
            painter.setPen(QPen(QColor(p["accent"]), width, Qt.PenStyle.SolidLine,
                                Qt.PenCapStyle.RoundCap))
            painter.drawArc(rect, 90 * 16, int(-360 * 16 * self._value))
        font = QFont(self.font())
        font.setPixelSize(30)
        font.setWeight(QFont.Weight.Bold)
        painter.setFont(font)
        painter.setPen(QColor(p["text"]))
        painter.drawText(QRectF(0, size / 2 - 34, size, 40),
                         Qt.AlignmentFlag.AlignCenter, f"{round(self._value * 100)}%")
        font.setPixelSize(12)
        font.setWeight(QFont.Weight.Normal)
        painter.setFont(font)
        painter.setPen(QColor(p["muted"]))
        painter.drawText(QRectF(0, size / 2 + 8, size, 22),
                         Qt.AlignmentFlag.AlignCenter, self._caption)
        painter.end()


# ---------------------------------------------------------------- 提示条
class Toast(QFrame):
    """浮在右下角的短提示，自动淡出。"""

    def __init__(self, parent: QWidget, text: str, kind: str = "info",
                 duration: int = 2600):
        super().__init__(parent)
        p = theme.palette()
        colors = {"info": "accent", "ok": "green", "warn": "amber", "err": "red"}
        ic = {"info": "info", "ok": "check-circle", "warn": "warning", "err": "warning"}
        self.setObjectName("toast")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setStyleSheet(
            f"QFrame#toast {{ background: {p['toast_bg']}; border: 1px solid {p['toast_border']};"
            f" border-radius: 12px; }}")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 9, 16, 9)
        lay.setSpacing(9)
        lay.addWidget(IconLabel(ic.get(kind, "info"), colors.get(kind, "accent"), 16))
        lab = make_label(text, "body")
        lay.addWidget(lab)
        add_shadow(self, blur=24, dy=6, alpha=50)
        self._opacity = 1.0
        self._anim = QPropertyAnimation(self, b"windowOpacity", self)
        self._anim.setDuration(180)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._fade_out)
        self._duration = duration
        self.adjustSize()

    def start(self) -> None:
        self._timer.start(self._duration)
        self.show()
        self.raise_()

    def _fade_out(self) -> None:
        # 子控件不能设 windowOpacity，直接淡出换隐藏 + 延迟销毁，避免闪烁
        try:
            self.hide()
        finally:
            self.deleteLater()


def show_toast(host: QWidget, text: str, kind: str = "info", duration: int = 2600,
               bottom_margin: int = 24, right_margin: int = 28) -> None:
    """在 host 右下角弹一条提示；多条同时出现时向上错开。"""
    existing = [w for w in host.findChildren(Toast) if w.isVisible()]
    toast = Toast(host, text, kind, duration)
    toast.adjustSize()
    y = host.height() - toast.height() - bottom_margin
    for other in existing:
        y -= other.height() + 8
    toast.move(host.width() - toast.width() - right_margin, max(8, y))
    toast.start()
