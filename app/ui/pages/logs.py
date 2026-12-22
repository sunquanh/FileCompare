"""运行日志页：等宽日志面板，按级别着色，支持级别筛选、自动滚动开关与复制。"""
from __future__ import annotations

import html
from datetime import datetime

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QApplication, QFrame, QHBoxLayout, QPlainTextEdit,
                               QVBoxLayout, QWidget)

from .. import theme
from ..widgets import Button, Segmented, ToggleSwitch, make_label, make_divider
from .base import Page, make_header

_MAX_LINES = 3000
_TRIM_TO = 2600


class LogPage(Page):
    # 工作线程也会写日志：通过信号排队回主线程再动控件
    incoming = Signal(str, str)

    def __init__(self, win, parent=None):
        super().__init__(win, parent)
        self._lines = 0
        self._entries: list[tuple[str, str, str]] = []
        self._filter = "all"
        self._auto = True
        self.incoming.connect(self._append)
        self._build()

    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(32, 24, 32, 22)
        outer.setSpacing(0)

        actions = QWidget()
        al = QHBoxLayout(actions)
        al.setContentsMargins(0, 0, 0, 0)
        al.setSpacing(4)
        self.btn_copy = Button("复制", "ghost", icon="copy", height=34,
                               icon_size=15, command=self.copy_all)
        self.btn_clear = Button("清空", "ghost", icon="trash", height=34,
                                icon_size=15, command=self.clear)
        al.addWidget(self.btn_copy)
        al.addWidget(self.btn_clear)
        outer.addWidget(make_header(
            "运行日志", "扫描过程中的步骤、跳过项和清理记录都在这里。",
            right=actions))

        panel = QFrame(self)
        panel.setObjectName("logPanel")
        outer.addSpacing(18)
        outer.addWidget(panel, 1)
        play = QVBoxLayout(panel)
        play.setContentsMargins(1, 1, 1, 1)
        play.setSpacing(0)

        bar = QFrame(panel)
        bar.setObjectName("logBar")
        bar.setFixedHeight(40)
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(14, 0, 10, 0)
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
        self.seg_filter = Segmented(
            [("all", "全部"), ("ok", "成功"), ("warn", "警告"), ("err", "错误")],
            value="all", compact=True, command=self._set_filter)
        bl.addWidget(self.seg_filter)
        bl.addSpacing(8)
        self.sw_auto = ToggleSwitch(checked=True, command=self._set_auto)
        self.sw_auto.setToolTip("新日志出现时自动滚动到底部")
        bl.addWidget(self.sw_auto)
        auto_label = make_label("自动滚动", "muted")
        auto_label.setCursor(Qt.CursorShape.PointingHandCursor)
        bl.addWidget(auto_label)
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
        stamp = f"{datetime.now():%H:%M:%S}"
        self._entries.append((stamp, message, level))
        if len(self._entries) > _MAX_LINES:
            self._entries = self._entries[-_TRIM_TO:]
            self._rebuild()
            return
        if not self._matches(level):
            return
        scrollbar = self.view.verticalScrollBar()
        at_bottom = scrollbar.value() >= scrollbar.maximum() - 4
        self._write(stamp, message, level)
        self._lines += 1
        if self._auto or at_bottom:
            self.view.verticalScrollBar().setValue(
                self.view.verticalScrollBar().maximum())

    def _matches(self, level: str) -> bool:
        return self._filter == "all" or level == self._filter

    def _write(self, stamp: str, message: str, level: str) -> None:
        p = theme.palette()
        colors = {"ok": p["green"], "warn": p["amber"], "err": p["red"]}
        color = colors.get(level, p["text_dim"])
        text = html.escape(message).replace("\n", "<br>")
        self.view.appendHtml(
            f'<span style="color:{p["faint"]}">{stamp}</span>&nbsp;&nbsp;'
            f'<span style="color:{color}">●</span>&nbsp;'
            f'<span style="color:{color}">{text}</span>')

    def _rebuild(self) -> None:
        self.view.clear()
        shown = 0
        for stamp, message, level in self._entries:
            if self._matches(level):
                self._write(stamp, message, level)
                shown += 1
        self._lines = shown
        if self._auto:
            self.view.verticalScrollBar().setValue(
                self.view.verticalScrollBar().maximum())

    # ------------------------------------------------------------ 操作
    def _set_filter(self, value) -> None:
        self._filter = str(value)
        self._rebuild()

    def _set_auto(self, value) -> None:
        self._auto = bool(value)
        if self._auto:
            self.view.verticalScrollBar().setValue(
                self.view.verticalScrollBar().maximum())

    def copy_all(self) -> None:
        rows = [f"{stamp}  {message}" for stamp, message, level in self._entries
                if self._matches(level)]
        if not rows:
            self.win.toast("当前筛选下没有日志", "info")
            return
        app = QApplication.instance()
        if app is not None:
            app.clipboard().setText("\n".join(rows))
        self.win.toast(f"已复制 {len(rows)} 条日志", "ok")

    def clear(self) -> None:
        self._entries = []
        self.view.clear()
        self._lines = 0

    def refresh_theme(self) -> None:
        self._dot.setStyleSheet(
            f"background: {theme.palette()['green']}; border-radius: 4px;")
        if self._entries:
            self._rebuild()
