"""去水印前后对照弹窗：左边原图、右边结果，同步缩放拖动。"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import QDialog, QHBoxLayout, QVBoxLayout

from ...core.thumbnails import pil_to_qimage
from ..imageview import ImagePane
from ..widgets import Button, make_label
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
        self.zoom = 0.0
        self.pan = [0.0, 0.0]
        self._drag = None
        self._build(note)
        self._load()

    def _build(self, note: str) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 12, 16, 12)
        outer.setSpacing(8)

        head = QHBoxLayout()
        head.setSpacing(12)
        head.addWidget(make_label("处理前", "h3"))
        if note:
            head.addWidget(make_label(note, "muted"))
        head.addStretch(1)
        after = make_label("处理后", "h3")
        after.setProperty("tone", "green")
        head.addWidget(after)
        outer.addLayout(head)

        body = QHBoxLayout()
        body.setSpacing(6)
        self.pane_before = ImagePane(self, placeholder="加载中…",
                                     zoom_enabled=False, pan_enabled=False)
        self.pane_after = ImagePane(self, placeholder="加载中…",
                                    zoom_enabled=False, pan_enabled=False)
        for pane in (self.pane_before, self.pane_after):
            pane.installEventFilter(self)
            body.addWidget(pane, 1)
        outer.addLayout(body, 1)

        foot = QHBoxLayout()
        foot.addWidget(make_label("滚轮缩放 · 拖动平移 · Esc 关闭", "muted"))
        foot.addStretch(1)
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
            self.pane_before.set_image(pil_to_qimage(before))
            self.pane_after.set_image(pil_to_qimage(after))
            self._apply()

        def fail(_exc, _tb):
            self.pane_before.set_placeholder("这张图读不出来")
            self.pane_after.set_placeholder("这张图读不出来")

        self.win.runner.submit(work, on_ok=done, on_err=fail, name="light-preview")

    def _apply(self) -> None:
        for pane in (self.pane_before, self.pane_after):
            pane.zoom = self.zoom
            pane.pan = list(self.pan)
            pane.update()

    # ------------------------------------------------------------ 交互
    def eventFilter(self, obj, event):  # noqa: N802
        if obj in (self.pane_before, self.pane_after):
            etype = event.type()
            if etype == QEvent.Type.Wheel:
                delta = event.angleDelta().y()
                if delta:
                    base = self.zoom if self.zoom > 0 else (
                        self.pane_before.fit_scale() or 1.0)
                    factor = 1.15 if delta > 0 else 1 / 1.15
                    self.zoom = max(0.05, min(12.0, base * factor))
                    self._apply()
                return True
            if etype == QEvent.Type.MouseButtonPress and \
                    event.button() == Qt.MouseButton.LeftButton:
                self._drag = (event.position().x(), event.position().y(),
                              list(self.pan))
                obj.setCursor(Qt.CursorShape.ClosedHandCursor)
                return True
            if etype == QEvent.Type.MouseMove and self._drag is not None:
                x0, y0, base = self._drag
                self.pan = [base[0] + (event.position().x() - x0),
                            base[1] + (event.position().y() - y0)]
                self._apply()
                return True
            if etype == QEvent.Type.MouseButtonRelease and \
                    event.button() == Qt.MouseButton.LeftButton and \
                    self._drag is not None:
                self._drag = None
                obj.unsetCursor()
                return True
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event):  # noqa: N802
        if event.key() == Qt.Key.Key_Escape:
            self.close()
            return
        super().keyPressEvent(event)
