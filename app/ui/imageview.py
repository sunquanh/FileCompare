"""可缩放平移的图片窗格与滑动对比控件：对比弹窗与去水印对照共用。"""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from . import icons, theme


class ImagePane(QWidget):
    """画一张 QImage：滚轮缩放（0=适应窗口）、拖动平移，可叠加自绘内容。"""

    def __init__(self, parent=None, placeholder: str = "加载中…",
                 zoom_enabled: bool = True, pan_enabled: bool = True,
                 placeholder_color: str = "muted", checkerboard: bool = False):
        super().__init__(parent)
        self._image: QImage | None = None
        self._placeholder = placeholder
        self._placeholder_color = placeholder_color
        self._zoom_enabled = zoom_enabled
        self._pan_enabled = pan_enabled
        self._checkerboard = checkerboard
        self._darkroom = False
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
        bg = QColor(p["darkroom"]) if self._darkroom else QColor(p["card_inset"])
        painter.fillRect(self.rect(), bg)
        if self._checkerboard:
            tile = 14
            alt = QColor(p["bg_soft"])
            for y in range(0, self.height(), tile):
                start = 0 if (y // tile) % 2 == 0 else tile
                for x in range(start, self.width(), tile * 2):
                    painter.fillRect(x, y, tile, tile, alt)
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


class SplitPane(QWidget):
    """滑动对比窗格：左原图 / 右结果，拖动中线看差异。

    单图模式下若开启 `editable_boxes`，可在图上拖框标注区域、右键删除；
    框由外部通过 `box_provider` 提供，增删通过信号回传。
    """

    box_added = Signal(object)
    box_removed = Signal(int)
    split_changed = Signal(float)
    mask_changed = Signal(bool)
    zoom_changed = Signal(float)

    def __init__(self, parent=None, placeholder: str = "加载中…",
                 zoom_enabled: bool = True, pan_enabled: bool = True,
                 editable_boxes: bool = False, box_provider=None,
                 box_labels: bool = False, placeholder_color: str = "muted"):
        super().__init__(parent)
        self._before: QImage | None = None
        self._after: QImage | None = None
        self._placeholder = placeholder
        self._placeholder_color = placeholder_color
        self._zoom_enabled = zoom_enabled
        self._pan_enabled = pan_enabled
        self._editable_boxes = editable_boxes
        self._box_provider = box_provider
        self._box_labels = box_labels
        self._checkerboard = False
        self._darkroom = False
        self._mode = "before"            # before | after | split
        self._tool = "auto"              # auto | split | box | brush | eraser | pan
        self._split = 0.5
        self.zoom = 0.0                  # 0 表示适应窗口
        self.pan = [0.0, 0.0]
        self._drag = None                # (kind, x0, y0, base)
        self._box_drag = None            # (x0, y0)
        self._box_cur = None             # (x, y)
        self._hover_div = False
        self._brush_size = 28            # 屏幕像素直径
        self._mask_img: QImage | None = None
        self._mask_dirty = False
        self._painting = False
        self._last_paint_pt: QPointF | None = None
        self._hover_pos: QPointF | None = None
        self._overlay_img: QImage | None = None
        self._space_pan = False
        self.setMouseTracking(True)
        self.setMinimumSize(160, 120)

    # ------------------------------------------------------------ 数据
    def set_darkroom(self, enabled: bool) -> None:
        self._darkroom = bool(enabled)
        self.update()

    def set_before(self, image: QImage | None) -> None:
        self._before = image
        self._overlay_img = None
        self._init_mask_for(image)
        if image is None:
            self._after = None
            self._mode = "before"
        self.update()

    def set_after(self, image: QImage | None) -> None:
        self._after = image
        if image is None and self._mode != "before":
            self._mode = "before"
        self.update()

    def set_images(self, before: QImage | None, after: QImage | None) -> None:
        same_size = (self._before is not None and before is not None
                     and self._before.size() == before.size())
        self._before = before
        self._after = after
        if not same_size:
            self._init_mask_for(before)
        self._mode = "split" if (before is not None and after is not None) else "before"
        self._split = 0.5
        self.zoom = 0.0
        self.pan = [0.0, 0.0]
        self.zoom_changed.emit(self.scale())
        self.update()

    def _init_mask_for(self, image: QImage | None) -> None:
        if image is None or image.isNull():
            self._mask_img = None
            self._mask_dirty = False
            self.mask_changed.emit(False)
            return
        self._mask_img = QImage(image.width(), image.height(),
                                QImage.Format.Format_ARGB32_Premultiplied)
        self._mask_img.fill(Qt.GlobalColor.transparent)
        self._mask_dirty = False
        self.mask_changed.emit(False)

    def tool(self) -> str:
        return self._tool

    def set_tool(self, tool: str) -> None:
        if tool not in ("auto", "split", "box", "brush", "eraser", "pan"):
            tool = "auto"
        self._tool = tool
        self._box_drag = None
        self._box_cur = None
        self._painting = False
        self._last_paint_pt = None
        self.update()

    def set_brush_size(self, size: int) -> None:
        self._brush_size = max(4, min(140, int(size)))
        self.update()

    def brush_size(self) -> int:
        return self._brush_size

    def has_mask(self) -> bool:
        return bool(self._mask_dirty and self._mask_img is not None)

    def clear_mask(self) -> None:
        if self._mask_img is not None:
            self._mask_img.fill(Qt.GlobalColor.transparent)
        self._mask_dirty = False
        self.mask_changed.emit(False)
        self.update()

    def export_mask_bool(self):
        """将当前画笔掩膜导出为 bool numpy 数组（与 before 图像同尺寸）。"""
        import numpy as np
        if self._mask_img is None or not self._mask_dirty:
            return None
        img = self._mask_img.convertToFormat(QImage.Format.Format_RGBA8888)
        w, h = img.width(), img.height()
        ptr = img.constBits()
        arr = np.frombuffer(ptr, dtype=np.uint8).reshape((h, img.bytesPerLine() // 4, 4))
        alpha = arr[:, :w, 3]
        mask = alpha > 16
        return mask.copy() if mask.any() else None

    def set_overlay_mask(self, mask_bool) -> None:
        """设置水印检测高亮叠加层（bool numpy 数组），None 则清除。"""
        import numpy as np
        if mask_bool is None or not np.any(mask_bool):
            self._overlay_img = None
            self.update()
            return
        m = np.asarray(mask_bool, dtype=bool)
        h, w = m.shape
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[m] = (245, 181, 68, 128)  # 琥珀色半透明高亮
        qimg = QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
        self._overlay_img = qimg
        self.update()

    def set_placeholder(self, text: str) -> None:
        self._placeholder = text
        self.update()

    def before_image(self) -> QImage | None:
        return self._before

    def after_image(self) -> QImage | None:
        return self._after

    def mode(self) -> str:
        return self._mode

    def set_mode(self, mode: str) -> None:
        if mode == "split" and (self._before is None or self._after is None):
            mode = "before"
        if mode not in ("before", "after", "split"):
            mode = "before"
        if mode == "after" and self._after is None:
            mode = "before"
        self._mode = mode
        self.update()

    def split(self) -> float:
        return self._split

    def set_split(self, value: float, emit: bool = False) -> None:
        value = max(0.0, min(1.0, float(value)))
        if abs(value - self._split) < 1e-6:
            return
        self._split = value
        self.update()
        if emit:
            self.split_changed.emit(value)

    def reset_view(self) -> None:
        self.zoom = 0.0
        self.pan = [0.0, 0.0]
        self.update()

    def set_fit(self) -> None:
        self.reset_view()

    def set_actual(self) -> None:
        self.zoom = 1.0
        self.pan = [0.0, 0.0]
        self.update()

    def _active(self) -> QImage | None:
        if self._mode == "after" and self._after is not None:
            return self._after
        return self._before if self._before is not None else self._after

    def fit_scale(self) -> float:
        img = self._active()
        if img is None or img.isNull():
            return 1.0
        w, h = max(self.width(), 1), max(self.height(), 1)
        return min((w - 16) / img.width(), (h - 16) / img.height())

    def scale(self) -> float:
        return self.zoom if self.zoom > 0 else self.fit_scale()

    def image_rect(self) -> QRectF:
        img = self._active()
        if img is None or img.isNull():
            return QRectF()
        s = self.scale()
        w, h = img.width() * s, img.height() * s
        cx = self.width() / 2 + self.pan[0]
        cy = self.height() / 2 + self.pan[1]
        return QRectF(cx - w / 2, cy - h / 2, w, h)

    def _boxes(self) -> list:
        if self._box_provider is None:
            return []
        try:
            return list(self._box_provider())
        except Exception:
            return []

    def _divider_x(self) -> float:
        rect = self.image_rect()
        return rect.left() + rect.width() * self._split

    def _near_divider(self, x: float) -> bool:
        if self._mode != "split" or not self._before or not self._after:
            return False
        rect = self.image_rect()
        if rect.width() <= 0:
            return False
        return (rect.left() - 10 <= x <= rect.right() + 10
                and abs(x - self._divider_x()) <= 14)

    def _to_frac(self, x: float, y: float):
        rect = self.image_rect()
        if rect.width() <= 0 or rect.height() <= 0:
            return None

        def clamp(v):
            return min(max(v, 0.0), 1.0)

        return (clamp((x - rect.left()) / rect.width()),
                clamp((y - rect.top()) / rect.height()))

    def _box_at(self, pos: QPointF) -> int:
        rect = self.image_rect()
        if rect.width() <= 0:
            return -1
        for i in range(len(self._boxes()) - 1, -1, -1):
            b = self._boxes()[i]
            br = QRectF(rect.left() + b[0] * rect.width(),
                        rect.top() + b[1] * rect.height(),
                        (b[2] - b[0]) * rect.width(),
                        (b[3] - b[1]) * rect.height())
            if br.contains(pos):
                return i
        return -1

    # ------------------------------------------------------------ 绘制
    def paint_empty(self, painter: QPainter) -> None:
        """没有图时的占位；子类可覆写画更丰富的空态。"""
        painter.setPen(QColor(theme.palette()[self._placeholder_color]))
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._placeholder)

    def paintEvent(self, event):  # noqa: N802
        p = theme.palette()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        bg = QColor(p["darkroom"]) if self._darkroom else QColor(p["card_inset"])
        painter.fillRect(self.rect(), bg)
        if self._checkerboard:
            tile = 14
            alt = QColor(p["bg_soft"])
            for y in range(0, self.height(), tile):
                start = 0 if (y // tile) % 2 == 0 else tile
                for x in range(start, self.width(), tile * 2):
                    painter.fillRect(x, y, tile, tile, alt)
        before, after = self._before, self._after
        if (before is None or before.isNull()) and (after is None or after.isNull()):
            self.paint_empty(painter)
            painter.end()
            return
        target = self.image_rect()
        if target.width() <= 0:
            painter.end()
            return
        if self._mode == "split" and before is not None and after is not None:
            painter.drawImage(target, after)
            left_w = target.width() * self._split
            if left_w > 0.5:
                painter.save()
                painter.setClipRect(QRectF(target.left(), target.top() - 1,
                                           left_w, target.height() + 2))
                painter.drawImage(target, before)
                painter.restore()
            self._paint_divider(painter, target, p)
            self._paint_tags(painter, target, p)
        elif self._mode == "after" and after is not None:
            painter.drawImage(target, after)
        else:
            painter.drawImage(target, before if before is not None else after)
        if self._overlay_img is not None and not self._overlay_img.isNull():
            painter.drawImage(target, self._overlay_img)
        if self._mask_img is not None and self._mask_dirty:
            painter.drawImage(target, self._mask_img)
        self._paint_boxes(painter, target, p)
        if (self._tool in ("brush", "eraser") and self._hover_pos is not None
                and target.contains(self._hover_pos)):
            r = self._brush_size / 2.0
            color = QColor("#EB484D") if self._tool == "brush" else QColor("#38BDF8")
            painter.setPen(QPen(color, 1.5))
            fill = QColor(color)
            fill.setAlpha(35)
            painter.setBrush(fill)
            painter.drawEllipse(self._hover_pos, r, r)
        painter.end()

    def _paint_divider(self, painter: QPainter, target: QRectF, p: dict) -> None:
        x = target.left() + target.width() * self._split
        top, bottom = target.top(), target.bottom()
        if x < target.left() - 1 or x > target.right() + 1:
            return
        painter.setPen(QPen(QColor(0, 0, 0, 70), 4))
        painter.drawLine(QPointF(x, top), QPointF(x, bottom))
        painter.setPen(QPen(QColor("#FFFFFF"), 2))
        painter.drawLine(QPointF(x, top), QPointF(x, bottom))
        cy = target.center().y()
        r = 11.0
        painter.setPen(QPen(QColor("#FFFFFF"), 2))
        painter.setBrush(QColor(p["accent"]))
        painter.drawEllipse(QPointF(x, cy), r, r)
        dpr = round(max(1.0, float(self.devicePixelRatioF() or 1.0)), 1)
        pix = icons.icon_pixmap("arrow-left-right", "#FFFFFF", 13, dpr)
        painter.drawPixmap(int(round(x - 6.5)), int(round(cy - 6.5)), pix)

    def _paint_tags(self, painter: QPainter, target: QRectF, p: dict) -> None:
        font = QFont(self.font())
        font.setPixelSize(11)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        for text, left_side in (("原图", True), ("结果", False)):
            w = 40.0
            h = 22.0
            x = target.left() + 8 if left_side else target.right() - 8 - w
            y = target.top() + 8
            badge = QRectF(x, y, w, h)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(10, 14, 22, 150))
            painter.drawRoundedRect(badge, 6, 6)
            painter.setPen(QColor("#FFFFFF"))
            painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, text)

    def _paint_boxes(self, painter: QPainter, target: QRectF, p: dict) -> None:
        boxes = self._boxes()
        font = QFont(self.font())
        font.setPixelSize(10)
        font.setWeight(QFont.Weight.Bold)
        for i, b in enumerate(boxes):
            rect = QRectF(target.left() + b[0] * target.width(),
                          target.top() + b[1] * target.height(),
                          (b[2] - b[0]) * target.width(),
                          (b[3] - b[1]) * target.height())
            fill = QColor("#EB484D")
            fill.setAlpha(34)
            painter.setBrush(fill)
            painter.setPen(QPen(QColor("#EB484D"), 2))
            painter.drawRect(rect)
            if self._box_labels:
                badge = QRectF(rect.left() - 1, rect.top() - 1, 18, 18)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor("#EB484D"))
                painter.drawRoundedRect(badge, 5, 5)
                painter.setFont(font)
                painter.setPen(QColor("#FFFFFF"))
                painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, str(i + 1))
        if self._box_drag is not None and self._box_cur is not None:
            a = self._to_frac(*self._box_drag)
            b = self._to_frac(*self._box_cur)
            if a and b:
                rect = QRectF(target.left() + min(a[0], b[0]) * target.width(),
                              target.top() + min(a[1], b[1]) * target.height(),
                              abs(b[0] - a[0]) * target.width(),
                              abs(b[1] - a[1]) * target.height())
                fill = QColor("#F5B544")
                fill.setAlpha(26)
                painter.setBrush(fill)
                pen = QPen(QColor("#F5B544"), 1.6)
                pen.setStyle(Qt.PenStyle.DashLine)
                painter.setPen(pen)
                painter.drawRect(rect)

    def _paint_stroke(self, p0: QPointF, p1: QPointF) -> None:
        if self._mask_img is None:
            return
        rect = self.image_rect()
        if rect.width() <= 0 or rect.height() <= 0:
            return
        sx = self._mask_img.width() / rect.width()
        sy = self._mask_img.height() / rect.height()
        img_p0 = QPointF((p0.x() - rect.left()) * sx, (p0.y() - rect.top()) * sy)
        img_p1 = QPointF((p1.x() - rect.left()) * sx, (p1.y() - rect.top()) * sy)
        pen_w = max(2.0, self._brush_size * (sx + sy) / 2.0)

        painter = QPainter(self._mask_img)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if self._tool == "eraser":
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
            pen = QPen(Qt.GlobalColor.transparent, pen_w,
                       Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                       Qt.PenJoinStyle.RoundJoin)
        else:
            color = QColor(235, 72, 77, 138)
            pen = QPen(color, pen_w,
                       Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                       Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        if img_p0 == img_p1:
            painter.setBrush(pen.color())
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(img_p0, pen_w / 2.0, pen_w / 2.0)
        else:
            painter.drawLine(img_p0, img_p1)
        painter.end()
        if self._tool == "brush":
            was_dirty = self._mask_dirty
            self._mask_dirty = True
            if not was_dirty:
                self.mask_changed.emit(True)
        else:
            self.mask_changed.emit(self._mask_dirty)
        self.update()

    # ------------------------------------------------------------ 交互
    def set_space_pan(self, active: bool) -> None:
        self._space_pan = bool(active)
        if active:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.unsetCursor()

    def wheelEvent(self, event):  # noqa: N802
        if not self._zoom_enabled or self._active() is None:
            return
        delta = event.angleDelta().y()
        if not delta:
            return
        base = self.zoom if self.zoom > 0 else self.fit_scale()
        factor = 1.15 if delta > 0 else 1 / 1.15
        self.zoom = max(0.05, min(12.0, base * factor))
        self.zoom_changed.emit(self.scale())
        self.update()
        event.accept()

    def mousePressEvent(self, event):  # noqa: N802
        pos = event.position()
        if self._active() is None:
            super().mousePressEvent(event)
            return
        if event.button() == Qt.MouseButton.MiddleButton and self._pan_enabled:
            self._drag = ("pan", pos.x(), pos.y(), list(self.pan))
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if event.button() == Qt.MouseButton.RightButton:
            if self._editable_boxes:
                idx = self._box_at(pos)
                if idx >= 0:
                    self.box_removed.emit(idx)
            return
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        if self._tool == "pan" or self._space_pan:
            self._drag = ("pan", pos.x(), pos.y(), list(self.pan))
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if self._tool in ("brush", "eraser") and self._mask_img is not None:
            self._painting = True
            self._last_paint_pt = pos
            self._paint_stroke(pos, pos)
            return
        if self._tool == "box" and self._editable_boxes:
            self._box_drag = (pos.x(), pos.y())
            self._box_cur = (pos.x(), pos.y())
            self.update()
            return
        if self._mode == "split" and self._tool in ("auto", "split"):
            if self._near_divider(pos.x()) or self.zoom <= 0 or not self._pan_enabled:
                self._drag = ("split", pos.x(), pos.y(), self._split)
            else:
                self._drag = ("pan", pos.x(), pos.y(), list(self.pan))
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif self._editable_boxes and self._tool in ("auto", "box"):
            self._box_drag = (pos.x(), pos.y())
            self._box_cur = (pos.x(), pos.y())
            self.update()
        elif self._pan_enabled:
            self._drag = ("pan", pos.x(), pos.y(), list(self.pan))
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):  # noqa: N802
        pos = event.position()
        self._hover_pos = pos
        if self._painting and self._last_paint_pt is not None:
            self._paint_stroke(self._last_paint_pt, pos)
            self._last_paint_pt = pos
            return
        if self._drag is not None:
            kind, x0, y0, base = self._drag
            if kind == "split":
                rect = self.image_rect()
                if rect.width() > 0:
                    self.set_split((pos.x() - rect.left()) / rect.width(), emit=True)
            else:
                self.pan = [base[0] + (pos.x() - x0), base[1] + (pos.y() - y0)]
                self.update()
            return
        if self._box_drag is not None:
            self._box_cur = (pos.x(), pos.y())
            self.update()
            return
        if self._active() is None:
            super().mouseMoveEvent(event)
            return
        rect = self.image_rect()
        inside = rect.contains(pos)
        if self._tool == "pan" or self._space_pan:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        elif self._tool in ("brush", "eraser"):
            self.setCursor(Qt.CursorShape.BlankCursor if inside
                           else Qt.CursorShape.ArrowCursor)
            self.update()
        elif self._tool == "box" and self._editable_boxes:
            self.setCursor(Qt.CursorShape.CrossCursor if inside
                           else Qt.CursorShape.ArrowCursor)
        elif self._mode == "split" and self._tool in ("auto", "split"):
            near = self._near_divider(pos.x())
            if near != self._hover_div:
                self._hover_div = near
            self.setCursor(Qt.CursorShape.SplitHCursor if (near or inside)
                           else Qt.CursorShape.ArrowCursor)
        elif self._editable_boxes:
            self.setCursor(Qt.CursorShape.CrossCursor if inside
                           else Qt.CursorShape.ArrowCursor)
        elif self._pan_enabled and self.zoom > 0:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):  # noqa: N802
        if event.button() == Qt.MouseButton.MiddleButton and self._drag is not None:
            self._drag = None
            self.unsetCursor()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            if self._painting:
                self._painting = False
                self._last_paint_pt = None
                self.update()
                return
            if self._box_drag is not None and self._box_cur is not None:
                a = self._to_frac(*self._box_drag)
                b = self._to_frac(*self._box_cur)
                self._box_drag = None
                self._box_cur = None
                if a and b:
                    box = (min(a[0], b[0]), min(a[1], b[1]),
                           max(a[0], b[0]), max(a[1], b[1]))
                    if (box[2] - box[0]) * (box[3] - box[1]) > 0.0004:
                        self.box_added.emit(box)
                self.update()
            if self._drag is not None:
                self._drag = None
                self.unsetCursor()
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._zoom_enabled:
            if self._tool not in ("brush", "eraser", "box"):
                self.reset_view()
                self.zoom_changed.emit(self.scale())
                return
        super().mouseDoubleClickEvent(event)

    def leaveEvent(self, event):  # noqa: N802
        self._hover_div = False
        self._hover_pos = None
        if self._tool in ("brush", "eraser"):
            self.update()
        super().leaveEvent(event)
