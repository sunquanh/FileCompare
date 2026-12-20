"""页面基类与公共布局件：页头、可滚动内容区。"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QScrollArea, QSizePolicy,
                               QVBoxLayout, QWidget)

from ..widgets import make_label


class Page(QWidget):
    """所有页面的基类；`on_show()` 在切到该页时被主窗口调用。"""

    title = ""
    subtitle = ""

    def __init__(self, win, parent=None):
        super().__init__(parent)
        self.win = win
        self.settings = win.settings
        self.setObjectName("page")

    def on_show(self) -> None:  # pragma: no cover - 默认空实现
        pass


def make_header(title: str, subtitle: str, right: QWidget | None = None,
                parent=None) -> QWidget:
    """页头：大标题 + 副标题，右侧可放标签或按钮。"""
    box = QWidget(parent)
    row = QHBoxLayout(box)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(12)
    col = QVBoxLayout()
    col.setContentsMargins(0, 0, 0, 0)
    col.setSpacing(4)
    col.addWidget(make_label(title, "h1"))
    col.addWidget(make_label(subtitle, "subtitle"))
    row.addLayout(col, 1)
    if right is not None:
        row.addWidget(right, 0, Qt.AlignmentFlag.AlignVCenter)
    return box


class ScrollBody(QScrollArea):
    """竖向滚动区；内容放进 `self.content` 的 `self.body` 布局。"""

    def __init__(self, parent=None, margins=(32, 24, 32, 24), spacing: int = 0,
                 widget_resizable: bool = True):
        super().__init__(parent)
        self.setWidgetResizable(widget_resizable)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.content = QWidget()
        self.content.setObjectName("page")
        self.body = QVBoxLayout(self.content)
        self.body.setContentsMargins(*margins)
        self.body.setSpacing(spacing)
        self.setWidget(self.content)

    def add(self, widget: QWidget, stretch: int = 0) -> None:
        self.body.addWidget(widget, stretch)

    def add_layout(self, layout, stretch: int = 0) -> None:
        self.body.addLayout(layout, stretch)

    def add_stretch(self, stretch: int = 1) -> None:
        self.body.addStretch(stretch)

    def scroll_to_top(self) -> None:
        self.verticalScrollBar().setValue(0)


def footer_bar(parent=None) -> tuple[QWidget, QHBoxLayout]:
    """底部固定操作栏：返回 (容器, 布局)，布局里左侧放提示、右侧放主按钮。"""
    bar = QWidget(parent)
    bar.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    lay = QHBoxLayout(bar)
    lay.setContentsMargins(32, 12, 32, 16)
    lay.setSpacing(8)
    return bar, lay
