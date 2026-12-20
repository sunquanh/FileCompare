"""模态对话框：确认 / 提示 / 输入。统一卡片样式，带遮罩与投影。"""
from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QKeyEvent
from PySide6.QtWidgets import (QDialog, QFrame, QHBoxLayout, QLineEdit,
                               QVBoxLayout, QWidget)

from . import theme
from .widgets import Button, IconBubble, add_shadow, make_label


class _Modal(QDialog):
    """盖住父窗口的半透明遮罩 + 居中卡片。"""

    def __init__(self, parent: QWidget | None, width: int = 452):
        host = parent.window() if parent is not None else None
        super().__init__(host)
        self._host = host
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setModal(True)
        self._card = QFrame(self)
        self._card.setObjectName("dialogCard")
        self._card.setFixedWidth(width)
        add_shadow(self._card, blur=48, dy=16, alpha=100)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 24, 24, 24)
        outer.addWidget(self._card, 0, Qt.AlignmentFlag.AlignCenter)
        self.body = QVBoxLayout(self._card)
        self.body.setContentsMargins(24, 22, 24, 20)
        self.body.setSpacing(0)
        if host is not None:
            self.setGeometry(host.frameGeometry())

    def paintEvent(self, event):  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 96))
        painter.drawRoundedRect(QRectF(self.rect()), 14, 14)
        painter.end()

    def keyPressEvent(self, event: QKeyEvent):  # noqa: N802
        if event.key() == Qt.Key.Key_Escape:
            self.reject()
            return
        super().keyPressEvent(event)


def _header(icon: str, title: str, tone: str) -> QWidget:
    box = QWidget()
    row = QHBoxLayout(box)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(14)
    colors = {
        "accent": ("accent", "accent_dim"),
        "amber": ("amber", "amber_dim"),
        "red": ("red", "red_dim"),
        "green": ("green", "green_dim"),
    }
    col, dim = colors.get(tone, colors["accent"])
    row.addWidget(IconBubble(icon, col, dim, 44, 21))
    lab = make_label(title, "dialogTitle")
    lab.setWordWrap(True)
    row.addWidget(lab, 1)
    return box


class _ConfirmDialog(_Modal):
    def __init__(self, parent, title, message, ok_text="确定", cancel_text="取消",
                 extra_text=None, danger=False, icon="warning", note=""):
        super().__init__(parent, 460)
        self.choice = "cancel"
        tone = "red" if danger else ("amber" if icon in ("warning", "trash") else "accent")
        if icon in ("info", "folder", "save", "history", "link", "edit"):
            tone = "accent"
        self.body.addWidget(_header(icon, title, tone))
        self.body.addSpacing(12)
        msg = make_label(message, "dialogMsg", wrap=True)
        msg.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.body.addWidget(msg)
        if note:
            self.body.addSpacing(10)
            self.body.addWidget(make_label(note, "dialogNote", wrap=True))
        self.body.addSpacing(22)
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addStretch(1)
        if extra_text:
            extra = Button(extra_text, "dangerSoft" if danger else "secondary",
                           height=36)
            extra.clicked.connect(lambda: self._done("extra"))
            row.addWidget(extra)
        if cancel_text:
            cancel = Button(cancel_text, "ghost", height=36)
            cancel.clicked.connect(lambda: self._done("cancel"))
            row.addWidget(cancel)
        ok = Button(ok_text, "danger" if danger else "primary", height=36)
        ok.setDefault(True)
        ok.clicked.connect(lambda: self._done("ok"))
        row.addWidget(ok)
        self.body.addLayout(row)
        self._ok = ok
        self._cancel = None

    def _done(self, value: str) -> None:
        self.choice = value
        self.accept() if value != "cancel" else self.reject()

    def keyPressEvent(self, event):  # noqa: N802
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._done("ok")
            return
        super().keyPressEvent(event)


class _PromptDialog(_Modal):
    def __init__(self, parent, title, message, value="", ok_text="保存",
                 icon="edit"):
        super().__init__(parent, 440)
        self.value = None
        self.body.addWidget(_header(icon, title, "accent"))
        self.body.addSpacing(12)
        self.body.addWidget(make_label(message, "dialogMsg", wrap=True))
        self.body.addSpacing(14)
        self.edit = QLineEdit(str(value or ""))
        self.edit.setMinimumHeight(38)
        self.edit.selectAll()
        self.edit.returnPressed.connect(self._ok)
        self.body.addWidget(self.edit)
        self.body.addSpacing(20)
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addStretch(1)
        cancel = Button("取消", "ghost", height=36)
        cancel.clicked.connect(self.reject)
        row.addWidget(cancel)
        ok = Button(ok_text, "primary", height=36)
        ok.setDefault(True)
        ok.clicked.connect(self._ok)
        row.addWidget(ok)
        self.body.addLayout(row)

    def _ok(self) -> None:
        text = self.edit.text().strip()
        if not text:
            self.edit.setFocus()
            return
        self.value = text
        self.accept()


def confirm(parent, title: str, message: str, ok_text: str = "确定",
            cancel_text: str = "取消", extra_text: str | None = None,
            danger: bool = False, icon: str = "warning", note: str = "") -> str:
    """三态确认：返回 "ok" / "extra" / "cancel"。"""
    dlg = _ConfirmDialog(parent, title, message, ok_text=ok_text,
                         cancel_text=cancel_text, extra_text=extra_text,
                         danger=danger, icon=icon, note=note)
    dlg.exec()
    return dlg.choice


def alert(parent, title: str, message: str, ok_text: str = "知道了",
          icon: str = "info") -> None:
    dlg = _ConfirmDialog(parent, title, message, ok_text=ok_text, cancel_text=None,
                         icon=icon)
    dlg.exec()


def prompt(parent, title: str, message: str, value: str = "",
           ok_text: str = "保存", icon: str = "edit") -> str | None:
    dlg = _PromptDialog(parent, title, message, value=value, ok_text=ok_text,
                        icon=icon)
    dlg.exec()
    return dlg.value
