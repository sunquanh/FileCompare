"""可缩放平移的图片窗格：对比弹窗与去水印对照共用。"""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QWidget

from . import theme


class ImagePane(QWidget):
    """画一张 QImage：滚轮缩放（0=适应窗口）、拖动平移，可叠加自绘内容。"""

    def __init__(self, parent=None, placeholder: str = "加载中…",
                 zoom_enabled: bool = True, pan_enabled: bool = True,
                 placeholder_color: str = "muted"):
        super().__init__(parent)
        self._image: QImage | None = None
        self._placeholder = placeholder
        self._placeholder_color = placeholder_color
        self._zoom_enabled = zoom_enabled
        self._pan_enabled = pan_enabled
        self.zoom = 0.0                      # 0 表示适应窗口
        self.pan = [0.0, 0.0]                # 相对居中位置的像素偏移
        self._drag = None
        self._overlay = None                 # callable(painter, pane)
        self._hover_cb = None                # callable(x, y) -> str | None
        self.setMouseTracking(True)
        self.setMinimumSize(160, 120)

    # ------------------------------------------------------------ 数据
    def set_image(self, image: QImage | None) -> None:
        self._image = image
        self.update()

    def image(self) -> QImage | None:
        return self._image

    def set_placeholder(self, text: str) -> None:
        self._placeholder = text
        self.update()

    def set_overlay(self, callback) -> None:
        self._overlay = callback
        self.update()

    def set_hover_callback(self, callback) -> None:
        self._hover_cb = callback

    def reset_view(self) -> None:
        self.zoom = 0.0
        self.pan = [0.0, 0.0]
        self.update()

    def set_fit(self) -> None:
        self.zoom = 0.0
        self.pan = [0.0, 0.0]
        self.update()

    def set_actual(self) -> None:
        self.zoom = 1.0
        self.pan = [0.0, 0.0]
        self.update()

    def fit_scale(self) -> float:
        img = self._image
        if img is None or img.isNull():
            return 1.0
        w, h = max(self.width(), 1), max(self.height(), 1)
        return min(w / img.width(), h / img.height())

    def scale(self) -> float:
        return self.zoom if self.zoom > 0 else self.fit_scale()

    def image_rect(self) -> QRectF:
        """图片当前画在窗格里的矩形（窗格坐标）。"""
        img = self._image
        if img is None or img.isNull():
            return QRectF()
        s = self.scale()
        w, h = img.width() * s, img.height() * s
        cx = self.width() / 2 + self.pan[0]
        cy = self.height() / 2 + self.pan[1]
        return QRectF(cx - w / 2, cy - h / 2, w, h)

    # ------------------------------------------------------------ 绘制
    def paintEvent(self, event):  # noqa: N802
        p = theme.palette()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.fillRect(self.rect(), QColor(p["card_inset"]))
        img = self._image
        if img is None or img.isNull():
            painter.setPen(QColor(p[self._placeholder_color]))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             self._placeholder)
            painter.end()
            return
        target = self.image_rect()
        painter.drawImage(target, img)
        if self._overlay is not None:
            try:
                self._overlay(painter, self)
            except Exception:
                pass
        painter.end()

    # ------------------------------------------------------------ 交互
    def wheelEvent(self, event):  # noqa: N802
        if not self._zoom_enabled:
            return
        delta = event.angleDelta().y()
        if not delta:
            return
        base = self.zoom if self.zoom > 0 else self.fit_scale()
        factor = 1.15 if delta > 0 else 1 / 1.15
        self.zoom = max(0.05, min(12.0, base * factor))
        self.update()
        event.accept()

    def mousePressEvent(self, event):  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._pan_enabled:
            self._drag = (event.position().x(), event.position().y(),
                          list(self.pan))
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):  # noqa: N802
        pos = event.position()
        if self._drag is not None:
            x0, y0, base = self._drag
            self.pan = [base[0] + (pos.x() - x0), base[1] + (pos.y() - y0)]
            self.update()
            return
        if self._hover_cb is not None:
            self._hover_cb(pos.x(), pos.y())
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._drag is not None:
            self._drag = None
            self.unsetCursor()
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event):  # noqa: N802
        if self._hover_cb is not None:
            self._hover_cb(-1.0, -1.0)
        super().leaveEvent(event)
