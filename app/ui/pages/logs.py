"""运行日志页：等宽日志面板，按级别着色，自动滚动到底部。"""
from __future__ import annotations

import html
from datetime import datetime

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QPlainTextEdit, QVBoxLayout,
                               QWidget)

from .. import theme
from ..widgets import Button, IconLabel, make_label, make_divider
from .base import Page, make_header

_MAX_LINES = 3000
_TRIM_TO = 2600


class LogPage(Page):
    # 工作线程也会写日志：通过信号排队回主线程再动控件
    incoming = Signal(str, str)

    def __init__(self, win, parent=None):
        super().__init__(win, parent)
        self._lines = 0
        self.incoming.connect(self._append)
        self._build()

    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(32, 24, 32, 22)
        outer.setSpacing(0)

        clear_btn = Button("清空日志", "ghost", icon="trash", height=34,
                           icon_size=15, command=self.clear)
        outer.addWidget(make_header(
            "运行日志", "扫描过程中的步骤、跳过项和清理记录都在这里。",
            right=clear_btn))

        panel = QFrame(self)
        panel.setObjectName("logPanel")
        outer.addSpacing(18)
        outer.addWidget(panel, 1)
        play = QVBoxLayout(panel)
        play.setContentsMargins(1, 1, 1, 1)
        play.setSpacing(0)

        bar = QFrame(panel)
        bar.setObjectName("logBar")
        bar.setFixedHeight(36)
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(14, 0, 14, 0)
        bl.setSpacing(7)
        dot = QWidget(bar)
        dot.setFixedSize(8, 8)
        dot.setStyleSheet(f"background: {theme.palette()['green']}; border-radius: 4px;")
        self._dot = dot
        bl.addWidget(dot)
        title = make_label("dedup · session", "muted")
        title.setStyleSheet("font-family: " + theme.MONO_FONT + "; font-size: 12px;")
        bl.addWidget(title)
        bl.addStretch(1)
        bl.addWidget(make_label("自动滚动", "faint"))
        play.addWidget(bar)
        play.addWidget(make_divider())

        self.view = QPlainTextEdit(panel)
        self.view.setObjectName("logView")
        self.view.setReadOnly(True)
        self.view.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.view.setMaximumBlockCount(_MAX_LINES + 20)
        self.view.setFrameShape(QFrame.Shape.NoFrame)
        self.view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        play.addWidget(self.view, 1)

    # ------------------------------------------------------------ 写入
    def add(self, message: str, level: str = "info") -> None:
        """任意线程可调：发信号回主线程追加。"""
        try:
            self.incoming.emit(str(message), str(level or "info"))
        except RuntimeError:
            pass

    def _append(self, message: str, level: str) -> None:
        p = theme.palette()
        colors = {"ok": p["green"], "warn": p["amber"], "err": p["red"]}
        color = colors.get(level, p["text_dim"])
        scrollbar = self.view.verticalScrollBar()
        at_bottom = scrollbar.value() >= scrollbar.maximum() - 4
        stamp = f"{datetime.now():%H:%M:%S}"
        text = html.escape(message).replace("\n", "<br>")
        self.view.appendHtml(
            f'<span style="color:{p["faint"]}">{stamp}</span>&nbsp;&nbsp;'
            f'<span style="color:{color}">{text}</span>')
        self._lines += 1
        if self._lines > _MAX_LINES:
            # 截掉最旧的几百行，避免日志无限长拖慢界面
            self._trim()
        if at_bottom:
            self.view.verticalScrollBar().setValue(
                self.view.verticalScrollBar().maximum())

    def _trim(self) -> None:
        from PySide6.QtGui import QTextCursor
        keep = _TRIM_TO
        cursor = QTextCursor(self.view.document())
        cursor.movePosition(QTextCursor.MoveOperation.Start)
        cursor.movePosition(QTextCursor.MoveOperation.Down,
                            QTextCursor.MoveMode.KeepAnchor, self._lines - keep)
        cursor.removeSelectedText()
        self._lines = keep

    def clear(self) -> None:
        self.view.clear()
        self._lines = 0

    def refresh_theme(self) -> None:
        self._dot.setStyleSheet(
            f"background: {theme.palette()['green']}; border-radius: 4px;")
