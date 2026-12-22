"""去水印前后对照弹窗：单窗滑动对比（拖中线看差异），支持滚轮缩放与拖动平移。"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QHBoxLayout, QVBoxLayout

from ...core.thumbnails import pil_to_qimage
from ..imageview import SplitPane
from ..widgets import Button, ElidedLabel, Segmented, make_label
from .compare import _load_rgb


class LightPreviewDialog(QDialog):
    def __init__(self, win, before, after, note: str = ""):
        super().__init__(win)
        self.win = win
        self.before_path = Path(before)
        self.after_path = Path(after)
        self.setWindowTitle(f"前后对照 · {self.after_path.name}")
        self.resize(1120, 720)
        self.setMinimumSize(760, 520)
        self._build(note)
        self._load()

    def _build(self, note: str) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 14, 16, 14)
        outer.setSpacing(10)

        head = QHBoxLayout()
        head.setSpacing(10)
        title = make_label("处理前后对比", "h2")
        head.addWidget(title)
        self._name = ElidedLabel(self.after_path.name, "muted")
        head.addWidget(self._name, 1)
        self.seg_view = Segmented(
            [("split", "滑动对比"), ("before", "原图"), ("after", "结果")],
            value="split", compact=True, command=self._set_mode)
        head.addWidget(self.seg_view)
        head.addWidget(Button("适应", "ghost", height=30, icon_size=13,
                              command=self._fit))
        head.addWidget(Button("1:1", "ghost", height=30, command=self._actual))
        outer.addLayout(head)

        self.pane = SplitPane(self, placeholder="加载中…",
                              zoom_enabled=True, pan_enabled=True)
        outer.addWidget(self.pane, 1)

        foot = QHBoxLayout()
        foot.setSpacing(8)
        hint = note or "拖动中线看差异"
        foot.addWidget(make_label(f"{hint} · 滚轮缩放 · 双击复位 · Esc 关闭", "muted"))
        foot.addStretch(1)
        self.btn_reveal = Button("打开所在文件夹", "ghost", icon="folder-open",
                                 height=32, icon_size=14, command=self._reveal)
        foot.addWidget(self.btn_reveal)
        close = Button("关闭", "secondary", height=32, command=self.close)
        close.setFixedWidth(88)
        foot.addWidget(close)
        outer.addLayout(foot)

    # ------------------------------------------------------------ 加载
    def _load(self) -> None:
        token = 1

        def work(_h):
            return _load_rgb(self.before_path, 2200), _load_rgb(self.after_path, 2200)

        def done(result):
            if token != 1:
                return
            before, after = result
            self.pane.set_images(pil_to_qimage(before), pil_to_qimage(after))
            self.pane.set_mode(self.seg_view.value())
            self._name.set_full_text(
                f"{self.after_path.name} · {before.width()} × {before.height()}")

        def fail(_exc, _tb):
            self.pane.set_placeholder("这张图读不出来")

        self.win.runner.submit(work, on_ok=done, on_err=fail, name="light-preview")

    # ------------------------------------------------------------ 交互
    def _set_mode(self, value) -> None:
        self.pane.set_mode(str(value))

    def _fit(self) -> None:
        self.pane.set_fit()

    def _actual(self) -> None:
        self.pane.set_actual()

    def _reveal(self) -> None:
        try:
            self.win.reveal_file(str(self.after_path))
        except Exception:
            pass

    def keyPressEvent(self, event):  # noqa: N802
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self.close()
            return
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            if self.pane.mode() != "split":
                self.seg_view.set_value("split")
                self.pane.set_mode("split")
            delta = -0.02 if key == Qt.Key.Key_Left else 0.02
            self.pane.set_split(self.pane.split() + delta, emit=True)
            return
        super().keyPressEvent(event)
