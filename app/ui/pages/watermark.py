"""照片去水印页：大预览 + 侧栏检查器。

交互要点：
- 照片可以直接拖到预览区，也可以点空态或「更换照片」选择；
- 在预览图上拖框＝只处理框里，框会以编号标签列在侧栏，可单独删除；
- 处理完成后预览区直接变成可拖动的「原图 / 结果」滑动对比；
- 处理中有遮罩、转圈、已用时间和取消按钮，不打断当前操作。
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import dedup_models as models
from PIL import Image, ImageOps
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                               QLineEdit, QScrollArea, QVBoxLayout, QWidget)

from ...core.thumbnails import pil_to_qimage
from ...services import watermark as wm_svc
from .. import icons, theme
from ..imageview import SplitPane
from ..widgets import (Button, Card, ElidedLabel, IconButton, IconLabel,
                       Segmented, ToggleSwitch, make_divider, make_label,
                       section_header)
from .base import Page, make_header
from .light_preview import LightPreviewDialog

_PHOTO_EXT = {str(e).lower() for e in models.PHOTO_EXT}


class _PreviewCanvas(SplitPane):
    """预览画布：空态拖放区 + 滑动对比 + 框选 + 处理中遮罩。"""

    dropped = Signal(str)
    browse_requested = Signal()

    def __init__(self, page):
        super().__init__(placeholder="", zoom_enabled=False, pan_enabled=False,
                         editable_boxes=True, box_provider=lambda: page.boxes,
                         box_labels=True)
        self.page = page
        self.setAcceptDrops(True)
        self.setMinimumHeight(340)
        self._busy = False
        self._busy_label = "处理中…"
        self._spin = 0
        self._started_at = 0.0
        self._drag_over = False
        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._tick)
        self.cancel_btn = Button("取消", "secondary", icon="stop", height=32,
                                 icon_size=14, command=page.cancel_run)
        self.cancel_btn.setParent(self)
        self.cancel_btn.hide()
        self.box_added.connect(page.add_box)
        self.box_removed.connect(page.remove_box)

    # ------------------------------------------------------------ 处理中遮罩
    def set_busy(self, busy: bool, label: str = "处理中…") -> None:
        self._busy = bool(busy)
        self._busy_label = label or "处理中…"
        if busy:
            self._started_at = time.monotonic()
            self._spin = 0
            self._timer.start()
            self.cancel_btn.setText("取消")
            self.cancel_btn.setEnabled(True)
        else:
            self._timer.stop()
        self.cancel_btn.setVisible(bool(busy))
        self._place_busy()
        self.update()

    def set_cancelling(self) -> None:
        self.cancel_btn.setText("正在取消…")
        self.cancel_btn.setEnabled(False)

    def _tick(self) -> None:
        self._spin = (self._spin + 14) % 360
        self.update()

    def _place_busy(self) -> None:
        if not hasattr(self, "cancel_btn"):
            return
        w = self.cancel_btn.sizeHint().width()
        self.cancel_btn.setFixedWidth(max(96, w))
        self.cancel_btn.move(int((self.width() - self.cancel_btn.width()) / 2),
                             int(self.height() / 2 + 52))

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        self._place_busy()

    # ------------------------------------------------------------ 拖放
    @staticmethod
    def _local_image(mime) -> str:
        if mime is None or not mime.hasUrls():
            return ""
        for url in mime.urls():
            if not url.isLocalFile():
                continue
            path = Path(url.toLocalFile())
            if path.is_file() and path.suffix.lower() in _PHOTO_EXT:
                return os.path.normpath(str(path))
        return ""

    def dragEnterEvent(self, event):  # noqa: N802
        if self._busy:
            event.ignore()
            return
        if self._local_image(event.mimeData()):
            event.acceptProposedAction()
            self._drag_over = True
            self.update()
        else:
            event.ignore()

    def dragLeaveEvent(self, event):  # noqa: N802
        self._drag_over = False
        self.update()
        super().dragLeaveEvent(event)

    def dropEvent(self, event):  # noqa: N802
        path = self._local_image(event.mimeData())
        self._drag_over = False
        self.update()
        if not path or self._busy:
            event.ignore()
            return
        event.acceptProposedAction()
        self.dropped.emit(path)

    # ------------------------------------------------------------ 绘制
    def paint_empty(self, painter: QPainter) -> None:
        p = theme.palette()
        w, h = self.width(), self.height()
        rect = QRectF(8, 8, max(10, w - 16), max(10, h - 16))
        if self._drag_over:
            pen = QPen(QColor(p["accent"]), 1.8, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(QColor(p["accent_soft"]))
        else:
            pen = QPen(QColor(p["border_strong"]), 1.4, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(QColor(p["card_inset"]))
        painter.drawRoundedRect(rect, 12, 12)

        cx, cy = w / 2, h / 2
        bubble = 58.0
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(p["accent_dim"]))
        painter.drawRoundedRect(QRectF(cx - bubble / 2, cy - 54, bubble, bubble),
                                17, 17)
        dpr = round(max(1.0, float(self.devicePixelRatioF() or 1.0)), 1)
        pix = icons.icon_pixmap("image", p["accent"], 27, dpr)
        painter.drawPixmap(int(round(cx - 13.5)), int(round(cy - 40.5)), pix)

        font = QFont(self.font())
        font.setPixelSize(15)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        painter.setPen(QColor(p["text"]))
        painter.drawText(QRectF(16, cy + 16, w - 32, 24),
                         Qt.AlignmentFlag.AlignCenter,
                         "松开鼠标开始处理" if self._drag_over else "把照片拖到这里")
        font.setPixelSize(12)
        font.setWeight(QFont.Weight.Normal)
        painter.setFont(font)
        painter.setPen(QColor(p["muted"]))
        painter.drawText(QRectF(16, cy + 42, w - 32, 20),
                         Qt.AlignmentFlag.AlignCenter,
                         "或点击选择照片 · 支持 JPG / PNG / WebP / BMP / TIFF")

    def paintEvent(self, event):  # noqa: N802
        has_image = self._before is not None and not self._before.isNull()
        if not has_image:
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.fillRect(self.rect(), QColor(theme.palette()["card_inset"]))
            self.paint_empty(painter)
            painter.end()
            return
        super().paintEvent(event)
        if self._busy:
            self._paint_busy()

    def _paint_busy(self) -> None:
        p = theme.palette()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        overlay = QColor(p["card"])
        overlay.setAlpha(224)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(overlay)
        painter.drawRoundedRect(QRectF(self.rect()), 12, 12)
        cx, cy = self.width() / 2, self.height() / 2 - 14
        r = 17.0
        painter.setPen(QPen(QColor(p["track_off"]), 3.2, Qt.PenStyle.SolidLine,
                            Qt.PenCapStyle.RoundCap))
        painter.drawEllipse(QPointF(cx, cy), r, r)
        painter.setPen(QPen(QColor(p["accent"]), 3.2, Qt.PenStyle.SolidLine,
                            Qt.PenCapStyle.RoundCap))
        painter.drawArc(QRectF(cx - r, cy - r, r * 2, r * 2),
                        int(-self._spin * 16), 110 * 16)
        font = QFont(self.font())
        font.setPixelSize(13)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        painter.setPen(QColor(p["text"]))
        painter.drawText(QRectF(0, cy + 24, self.width(), 22),
                         Qt.AlignmentFlag.AlignCenter, self._busy_label)
        elapsed = max(0.0, time.monotonic() - self._started_at)
        font.setPixelSize(12)
        font.setWeight(QFont.Weight.Normal)
        painter.setFont(font)
        painter.setPen(QColor(p["muted"]))
        sub = f"已用 {elapsed:.0f} 秒 · 可点下方取消" if elapsed >= 1 else "请稍候"
        painter.drawText(QRectF(0, cy + 46, self.width(), 20),
                         Qt.AlignmentFlag.AlignCenter, sub)
        painter.end()

    # ------------------------------------------------------------ 鼠标
    def mousePressEvent(self, event):  # noqa: N802
        if self._busy:
            return
        if self._before is None or self._before.isNull():
            if event.button() == Qt.MouseButton.LeftButton:
                self.browse_requested.emit()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):  # noqa: N802
        if self._before is None or self._before.isNull() or self._busy:
            return
        super().mouseReleaseEvent(event)

    def mouseMoveEvent(self, event):  # noqa: N802
        if self._before is None or self._before.isNull():
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            return
        if self._busy:
            return
        super().mouseMoveEvent(event)


class WatermarkPage(Page):
    PRESET_VALUES = {
        "rb": (70.0, 86.0, 28.5, 12.5),
        "lb": (1.5, 86.0, 28.5, 12.5),
        "bottom": (0.0, 90.0, 100.0, 10.0),
    }

    def __init__(self, win, parent=None):
        super().__init__(win, parent)
        self.busy = False
        self._handle = None
        self._preview_img = None
        self._photos_cache = None
        self._preview_path = None
        self._after_path: Path | None = None
        self._where = ""
        saved = self.settings.get("wm_boxes") or []
        self.boxes: list[tuple] = []
        for b in saved:
            if isinstance(b, (list, tuple)) and len(b) == 4:
                try:
                    self.boxes.append(tuple(float(v) for v in b))
                except (TypeError, ValueError):
                    pass
        self._auto_boxes = False
        self._warm_started = False
        self._last_mode = ""
        self._last_out = (None, True)
        self._fallback_pending = False
        self._status_body = "拖入照片开始"
        self._preview_dlg = None
        self._build()
        self._update_box_hint()

    # ------------------------------------------------------------ 界面
    def _build(self) -> None:
        st = self.settings
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        body = QWidget()
        outer.addWidget(body, 1)
        root = QVBoxLayout(body)
        root.setContentsMargins(32, 24, 32, 20)
        root.setSpacing(16)

        self.btn_run = Button("一键去水印", "primary", icon="sparkles",
                              height=42, icon_size=17, command=self.start_once)
        root.addWidget(make_header(
            "照片去水印",
            "拖入照片，一键处理；左右拖动中线查看对比。",
            right=self.btn_run))

        row = QHBoxLayout()
        row.setSpacing(16)
        root.addLayout(row, 1)

        # ---- 左：预览（主舞台）
        prev_card = Card(padding=14)
        row.addWidget(prev_card, 1)
        p = prev_card.body
        p.setSpacing(0)

        bar = QHBoxLayout()
        bar.setSpacing(8)
        bar.setContentsMargins(2, 0, 2, 0)
        bar.addWidget(IconLabel("image", "muted", 15))
        self.file_name = ElidedLabel("未选择照片", "fileName")
        bar.addWidget(self.file_name, 1)
        self.file_meta = make_label("", "muted")
        bar.addWidget(self.file_meta)
        self.seg_view = Segmented(
            [("split", "对比"), ("before", "原图"), ("after", "结果")],
            value="split", compact=True, command=self._view_changed)
        self.seg_view.setVisible(False)
        bar.addSpacing(4)
        bar.addWidget(self.seg_view)
        self.btn_change = Button("更换照片", "ghost", icon="folder-open",
                                 height=30, icon_size=14, command=self._browse)
        bar.addWidget(self.btn_change)
        p.addLayout(bar)
        p.addSpacing(10)

        self.canvas = _PreviewCanvas(self)
        self.canvas.dropped.connect(self.set_photo)
        self.canvas.browse_requested.connect(self._browse)
        p.addWidget(self.canvas, 1)
        p.addSpacing(10)

        foot = QHBoxLayout()
        foot.setSpacing(8)
        self.status = ElidedLabel("", "muted")
        foot.addWidget(self.status, 1)
        self.btn_open_out = Button("打开所在文件夹", "secondary", icon="folder-open",
                                   height=32, icon_size=14, command=self._open_output)
        self.btn_open_out.setVisible(False)
        foot.addWidget(self.btn_open_out)
        self.btn_compare = Button("大图对比", "soft", icon="compare",
                                  height=32, icon_size=14,
                                  command=self._open_preview_dialog)
        self.btn_compare.setVisible(False)
        foot.addWidget(self.btn_compare)
        p.addLayout(foot)

        # ---- 右：检查器侧栏
        side_wrap = QScrollArea()
        side_wrap.setFixedWidth(308)
        side_wrap.setWidgetResizable(True)
        side_wrap.setFrameShape(QFrame.Shape.NoFrame)
        side_wrap.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        side_wrap.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        side_card = Card(padding=16)
        s = side_card.body
        s.setSpacing(0)
        side_wrap.setWidget(side_card)
        row.addWidget(side_wrap)

        # 照片路径
        s.addWidget(section_header("照片", "image"))
        s.addSpacing(8)
        self.path_edit = QLineEdit()
        self.path_edit.setPlaceholderText("粘贴照片路径，回车加载")
        self.path_edit.setMinimumHeight(34)
        self.path_edit.setText(st.get("wm_photo", ""))
        self.path_edit.returnPressed.connect(self._on_path_entered)
        s.addWidget(self.path_edit)
        s.addSpacing(14)
        s.addWidget(make_divider())
        s.addSpacing(14)

        # 输出
        s.addWidget(section_header("输出", "save"))
        s.addSpacing(4)
        s.addWidget(self._switch_row(
            "存到「_去水印」子文件夹", "关闭后存在原图旁边，不覆盖原图",
            bool(st.get("wm_subdir", True)), self._on_switch_changed, "subdir"))
        s.addWidget(self._switch_row(
            "抹掉 GPS 定位", "输出图不带拍摄地点，其余 EXIF 保留",
            bool(st.get("wm_strip_gps", False)), self._on_switch_changed, "gps"))
        s.addSpacing(12)
        s.addWidget(make_divider())
        s.addSpacing(14)

        # 区域
        s.addWidget(section_header("区域", "crop"))
        s.addSpacing(6)
        self.box_empty = make_label("未框选 · 自动处理整张\n在预览图上拖动可框选局部，右键框可删除",
                                    "muted", wrap=True)
        s.addWidget(self.box_empty)
        self.box_list_layout = QVBoxLayout()
        self.box_list_layout.setContentsMargins(0, 0, 0, 0)
        self.box_list_layout.setSpacing(6)
        s.addLayout(self.box_list_layout)
        self.btn_clear_boxes = Button("清空区域", "ghost", height=28, icon_size=13,
                                      command=self._clear_boxes)
        self.btn_clear_boxes.setVisible(False)
        s.addWidget(self.btn_clear_boxes, 0, Qt.AlignmentFlag.AlignLeft)
        s.addSpacing(12)
        s.addWidget(make_divider())
        s.addSpacing(14)

        # 处理方式
        s.addWidget(section_header("处理方式", "sparkles"))
        s.addSpacing(8)
        self.hq_ready = bool(wm_svc.lama_available())
        self.seg_method = Segmented(
            [("auto", "自动"), ("hq", "LaMa"), ("pm", "纹理"), ("tiled", "平铺")],
            value=self._saved_method(), compact=True,
            command=self._method_changed)
        s.addWidget(self.seg_method, 0, Qt.AlignmentFlag.AlignLeft)
        s.addSpacing(6)
        self.hq_hint = make_label(wm_svc.lama_status(), "muted", wrap=True)
        s.addWidget(self.hq_hint)
        s.addSpacing(10)

        self.btn_more = Button("更多选项", "ghost", icon="chevron-down",
                               height=30, icon_size=14, command=self._toggle_more)
        s.addWidget(self.btn_more, 0, Qt.AlignmentFlag.AlignLeft)

        self.more_body = QWidget()
        md = QVBoxLayout(self.more_body)
        md.setContentsMargins(0, 0, 0, 0)
        md.setSpacing(0)
        md.addSpacing(8)
        md.addWidget(make_divider())
        md.addSpacing(12)
        md.addWidget(make_label("按数值指定区域", "h3"))
        md.addSpacing(8)
        preset = st.get("wm_preset", "rb")
        if preset not in self.PRESET_VALUES:
            preset = "rb"
        self.seg_preset = Segmented(
            [("rb", "右下角"), ("lb", "左下角"), ("bottom", "底部整条")],
            value=preset, compact=True, command=self._apply_preset)
        md.addWidget(self.seg_preset, 0, Qt.AlignmentFlag.AlignLeft)
        md.addSpacing(10)
        default = self.PRESET_VALUES.get(preset, self.PRESET_VALUES["rb"])
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)
        self.vars: dict[str, QLineEdit] = {}
        for idx, (key, label, value) in enumerate((
                ("left", "左边距 %", default[0]),
                ("top", "上边距 %", default[1]),
                ("width", "宽度 %", default[2]),
                ("height", "高度 %", default[3]))):
            cell = QWidget()
            cl = QVBoxLayout(cell)
            cl.setContentsMargins(0, 0, 0, 0)
            cl.setSpacing(3)
            cl.addWidget(make_label(label, "muted"))
            edit = QLineEdit(str(st.get("wm_" + key, value)))
            edit.setMinimumHeight(30)
            edit.returnPressed.connect(self.refresh_preview)
            cl.addWidget(edit)
            self.vars[key] = edit
            grid.addWidget(cell, idx // 2, idx % 2)
        md.addLayout(grid)
        md.addSpacing(10)
        tools_row = QHBoxLayout()
        tools_row.setSpacing(4)
        tools_row.addWidget(Button("添加区域", "secondary", height=30,
                                   icon="plus", icon_size=13,
                                   command=self._add_from_fields))
        tools_row.addWidget(Button("存标注框", "ghost", height=30,
                                   command=self._save_boxes_label))
        tools_row.addStretch(1)
        md.addLayout(tools_row)
        md.addSpacing(12)
        md.addWidget(make_divider())
        md.addSpacing(12)
        md.addWidget(make_label("整块补图（不认浅色）", "h3"))
        md.addSpacing(6)
        md.addWidget(make_label("深色或不透明水印才用：整块重画，纹理会被重建。",
                                "muted", wrap=True))
        md.addSpacing(8)
        self.btn_fill = Button("整块补图", "secondary", height=32,
                               icon="eraser", icon_size=14, command=self.start)
        md.addWidget(self.btn_fill, 0, Qt.AlignmentFlag.AlignLeft)
        self.more_body.setVisible(False)
        s.addWidget(self.more_body)
        s.addStretch(1)

        self._paint_status()
        self._lock(False)

    def _switch_row(self, title: str, desc: str, value: bool, command=None,
                    key: str = "") -> QWidget:
        box = QWidget()
        row = QHBoxLayout(box)
        row.setContentsMargins(0, 4, 0, 4)
        row.setSpacing(10)
        col = QVBoxLayout()
        col.setSpacing(2)
        col.addWidget(make_label(title, "body"))
        col.addWidget(make_label(desc, "muted", wrap=True))
        row.addLayout(col, 1)
        sw = ToggleSwitch(checked=value)
        if command is not None:
            sw.toggled.connect(lambda v, k=key: command(k, bool(v)))
        row.addWidget(sw, 0, Qt.AlignmentFlag.AlignVCenter)
        if key == "subdir":
            self.sw_subdir = sw
        elif key == "gps":
            self.sw_gps = sw
        return box

    def _on_switch_changed(self, key: str, value: bool) -> None:
        if key == "subdir":
            self.settings["wm_subdir"] = value
        elif key == "gps":
            self.settings["wm_strip_gps"] = value
        try:
            self.settings.save()
        except Exception:
            pass

    # ------------------------------------------------------------ 取值
    def _box(self):
        def num(key, fallback):
            try:
                return float(self.vars[key].text())
            except Exception:
                return fallback

        left = min(max(num("left", 70.0), 0.0), 99.0)
        top = min(max(num("top", 86.0), 0.0), 99.0)
        width = min(max(num("width", 28.5), 0.5), 100.0 - left)
        height = min(max(num("height", 12.5), 0.5), 100.0 - top)
        return (left / 100.0, top / 100.0,
                (left + width) / 100.0, (top + height) / 100.0)

    def _apply_preset(self, key) -> None:
        values = self.PRESET_VALUES.get(key)
        if not values:
            return
        for name, value in zip(("left", "top", "width", "height"), values):
            self.vars[name].setText(str(value))
        self.settings["wm_preset"] = key
        self.settings.save()
        self._add_from_fields()

    # ------------------------------------------------------------ 区域
    def _update_box_hint(self) -> None:
        while self.box_list_layout.count():
            item = self.box_list_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        n = len(self.boxes)
        self.box_empty.setVisible(n == 0)
        self.btn_clear_boxes.setVisible(n > 0)
        for i, b in enumerate(self.boxes):
            chip = QFrame()
            chip.setObjectName("boxChip")
            rl = QHBoxLayout(chip)
            rl.setContentsMargins(9, 3, 3, 3)
            rl.setSpacing(6)
            rl.addWidget(IconLabel("crop", "red", 13))
            text = (f"框 {i + 1} · {b[0] * 100:.0f}%, {b[1] * 100:.0f}% · "
                    f"{(b[2] - b[0]) * 100:.0f}%×{(b[3] - b[1]) * 100:.0f}%")
            rl.addWidget(make_label(text, "muted"), 1)
            rl.addWidget(IconButton("x", "删除这个框", size=24, icon_size=12,
                                    command=lambda idx=i: self.remove_box(idx)))
            self.box_list_layout.addWidget(chip)
        self.canvas.update()

    def add_box(self, box) -> None:
        self.boxes.append(tuple(box))
        self._auto_boxes = False
        self._remember_boxes()
        self._update_box_hint()

    def remove_box(self, index: int) -> None:
        if 0 <= index < len(self.boxes):
            self.boxes.pop(index)
            self._auto_boxes = False
            self._remember_boxes()
            self._update_box_hint()

    def _add_from_fields(self) -> None:
        box = self._box()
        if box[2] - box[0] < 0.01 or box[3] - box[1] < 0.01:
            self.win.toast("区域太小了，宽高至少 1%", "warn")
            return
        self.add_box(box)

    def _clear_boxes(self) -> None:
        self.boxes = []
        self._auto_boxes = False
        self._remember_boxes()
        self._update_box_hint()

    def _save_boxes_label(self) -> None:
        photos = self._photos_cache or []
        if not photos:
            self.win.toast("先选一张照片", "warn")
            return
        if not self.boxes:
            self.win.toast("先在右边预览上拖框选出水印区", "warn")
            return
        src = Path(photos[0])
        try:
            with Image.open(src) as im:
                width, height = ImageOps.exif_transpose(im).size
        except Exception as exc:
            self.win.toast(f"这张图读不出来：{exc}", "warn")
            return
        boxes = [[int(round(one[0] * width)), int(round(one[1] * height)),
                  int(round(one[2] * width)), int(round(one[3] * height))]
                 for one in self.boxes]
        target = src.with_name(src.stem + "_wm_boxes.json")
        try:
            target.write_text(json.dumps(
                {"source": str(src), "width": width, "height": height,
                 "boxes": boxes}, ensure_ascii=False, indent=1),
                encoding="utf-8")
        except Exception as exc:
            self.win.toast(f"标注写不进去：{exc}", "warn")
            return
        self.win.log(f"标注已存：{target}", "ok")
        self.win.toast("框已存成标注（下一步用 wm_label refine 细化）", "ok")

    def _remember_boxes(self) -> None:
        self.settings["wm_boxes"] = [list(b) for b in self.boxes]
        try:
            self.settings.save()
        except Exception:
            pass

    # ------------------------------------------------------------ 照片与预览
    def _on_path_entered(self) -> None:
        raw = self.path_edit.text().strip().strip('"')
        if not raw:
            self._reset_result()
            self._photos_cache = []
            self._load_preview()
            self._redraw()
            return
        self.set_photo(raw)

    def set_photo(self, path: str) -> None:
        path = os.path.normpath(str(path or "").strip().strip('"'))
        if not path:
            return
        if self._auto_boxes:
            self.boxes = []
            self._auto_boxes = False
            self._update_box_hint()
        self.path_edit.setText(path)
        self.settings["wm_photo"] = path
        try:
            self.settings.save()
        except Exception:
            pass
        self.refresh_preview()

    def _browse(self) -> None:
        hinted = self.path_edit.text().strip().strip('"')
        start = Path(hinted) if hinted else Path(
            self.settings.get("wm_photo") or self.settings.get("last_dir")
            or str(Path.home()))
        initial = str(start if start.is_dir() else start.parent)
        if not os.path.isdir(initial):
            initial = str(Path.home())
        patterns = " ".join("*" + e for e in sorted(models.PHOTO_EXT))
        chosen, _ = QFileDialog.getOpenFileName(
            self, "选择要处理的照片", initial,
            f"照片 ({patterns});;所有文件 (*.*)")
        if chosen:
            self.set_photo(chosen)

    def _photos(self) -> list:
        raw = self.path_edit.text().strip().strip('"')
        if not raw:
            return []
        path = Path(raw)
        return [path] if path.is_file() else []

    def on_show(self) -> None:
        if self._photos_cache is None:
            self.refresh_preview()
        else:
            self._redraw()
        if self.seg_method.value() == "hq":
            self.prewarm_model()

    def refresh_preview(self) -> None:
        self._photos_cache = self._photos()
        self._reset_result()
        self._load_preview()
        self._redraw()

    def _reset_result(self) -> None:
        self._after_path = None
        self.canvas.set_after(None)
        self.canvas.set_mode("before")
        self.seg_view.set_value("before")
        self.seg_view.setVisible(False)
        self.btn_open_out.setVisible(False)
        self.btn_compare.setVisible(False)

    def _load_preview(self) -> None:
        photos = self._photos_cache or []
        if not photos:
            self._preview_img = None
            self._preview_path = None
            self.canvas.set_before(None)
            self.file_name.set_full_text("未选择照片")
            self.file_meta.setText("")
            return
        first = photos[0]
        try:
            with Image.open(first) as im:
                size = ImageOps.exif_transpose(im).size
                thumb = ImageOps.exif_transpose(im).convert("RGB").copy()
            thumb.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
            self._preview_img = pil_to_qimage(thumb)
            self._preview_path = first
            self.canvas.set_before(self._preview_img)
        except Exception:
            self._preview_img = None
            self._preview_path = None
            self.canvas.set_before(None)
            self.file_name.set_full_text(first.name)
            self.file_meta.setText("读不出来")
            self._status_body = "这张图读不出来，换一张试试"
            return
        try:
            size_kb = first.stat().st_size / 1024.0
            size_text = (f"{size_kb / 1024:.1f} MB" if size_kb >= 1024
                         else f"{size_kb:.0f} KB")
        except Exception:
            size_text = ""
        self.file_name.set_full_text(first.name)
        self.file_meta.setText(f"{size[0]} × {size[1]}" + (f" · {size_text}" if size_text else ""))
        self.path_edit.setCursorPosition(0)
        self._status_body = "拖框可只处理局部；不拖则整张自动找"

    def _redraw(self) -> None:
        self.canvas.update()
        self._paint_status()

    def _view_changed(self, value) -> None:
        self.canvas.set_mode(str(value))
        if not self.boxes:
            if self.canvas.mode() == "split":
                self.box_empty.setText(
                    "未框选 · 自动处理整张\n切到「原图」或「结果」可拖框选局部")
            else:
                self.box_empty.setText(
                    "未框选 · 自动处理整张\n在预览图上拖动可框选局部，右键框可删除")

    # ------------------------------------------------------------ 档位
    def _toggle_more(self) -> None:
        show = self.more_body.isHidden()
        self.more_body.setVisible(show)
        self.btn_more.setText("收起选项" if show else "更多选项")
        self.btn_more.set_icon_name("chevron-up" if show else "chevron-down")

    def _saved_method(self) -> str:
        pick = self.settings.get("wm_method")
        if pick in ("auto", "hq", "pm", "tiled"):
            return pick
        if self.settings.get("wm_tiled"):
            return "tiled"
        if self.settings.get("wm_hq") and wm_svc.lama_available():
            return "hq"
        if self.settings.get("wm_pm"):
            return "pm"
        return "auto"

    def _method_changed(self, value) -> None:
        self.settings["wm_method"] = value
        self.settings["wm_hq"] = value == "hq"
        self.settings["wm_pm"] = value == "pm"
        self.settings["wm_tiled"] = value == "tiled"
        self.settings.save()
        if value == "hq":
            self.prewarm_model()
        self._paint_status()

    def _method(self) -> str:
        pick = self.seg_method.value() if hasattr(self, "seg_method") else "auto"
        return wm_svc.method_engine(pick, self.hq_ready)

    def _lock(self, busy: bool, label: str = "处理中…") -> None:
        self.busy = busy
        self.btn_run.setText(label if busy else "一键去水印")
        self.btn_run.setEnabled(not busy)
        self.btn_change.setEnabled(not busy)
        self.path_edit.setEnabled(not busy)
        fill = getattr(self, "btn_fill", None)
        if fill is not None:
            fill.setEnabled(not busy)
        self.canvas.set_busy(busy, label)

    def cancel_run(self) -> None:
        if not self.busy or self._handle is None:
            return
        try:
            self._handle.cancel.set()
        except Exception:
            return
        self.canvas.set_cancelling()
        self._paint_status("正在取消，等当前步骤结束…")
        self.win.log("去水印：已请求取消", "info")

    def _route_text(self) -> str:
        seg = getattr(self, "seg_method", None)
        if seg is not None and seg.value() == "tiled":
            return "按周期重建平铺"
        return "自动检测"

    def _paint_status(self, body: str | None = None) -> None:
        if body is not None:
            self._status_body = body
        try:
            self.status.set_full_text(f"{self._route_text()} · {self._status_body}")
        except RuntimeError:
            pass

    def prewarm_model(self) -> None:
        if not self.hq_ready or self._warm_started:
            return
        self._warm_started = True

        def work(_h):
            try:
                wm_svc.warmup_lama()
                return True, wm_svc.lama_status()
            except Exception as exc:
                return False, f"模型加载失败：{exc}"

        def done(payload):
            ok, text = payload
            self.on_model(ok, text)

        self.win.runner.submit(work, on_ok=done, name="lama-warm")

    def on_model(self, ok: bool, text: str) -> None:
        try:
            self.hq_hint.setText(text)
            self.hq_hint.setProperty("tone", "muted" if ok else "faint")
            self.hq_hint.style().unpolish(self.hq_hint)
            self.hq_hint.style().polish(self.hq_hint)
        except Exception:
            pass

    # ------------------------------------------------------------ 执行
    def _output_plan(self, photos):
        subdir = bool(self.sw_subdir.isChecked())
        self._last_out = (None, subdir)
        where = "照片旁边（_去水印）" if subdir else "照片旁边"
        return None, where, subdir

    def _warm_hint(self) -> str:
        """自动/LaMa 档在模型没加载时给一句提示。

        首次加载 LaMa（198 MB 模型）在这台机器上要 50~90 秒，期间没有任何
        进度可报；不提示的话用户会以为点了没反应。
        """
        if not self.hq_ready or wm_svc.lama_ready():
            return ""
        pick = self.seg_method.value() if hasattr(self, "seg_method") else "auto"
        if pick not in ("auto", "hq"):
            return ""
        return "首次加载 LaMa 模型约需 1 分钟，之后会缓存"

    def _run(self, work, label: str = "处理中…", name: str = "watermark") -> None:
        self._lock(True, label)
        hint = self._warm_hint()
        if hint:
            self._paint_status(hint)
            self.win.log(f"去水印：{hint}…", "info")

        def ok(result):
            self.on_done(result, self._where)

        def fail(exc, _tb):
            self.on_done({"done": 0, "skipped": 0, "total": len(self._photos_cache or []),
                          "failed": [(str(exc), str(exc))]}, self._where)

        self._handle = self.win.runner.submit(
            work, on_ok=ok, on_err=fail, on_progress=self.on_progress, name=name)

    def on_progress(self, payload) -> None:
        try:
            index, total, name = payload
            self._paint_status(f"处理中 {index:,}/{total:,} · {name}")
        except Exception:
            pass

    def start_once(self) -> None:
        if self.busy:
            return
        self._fallback_pending = bool(self.boxes)
        if self.boxes:
            self.start_light_boxes()
        else:
            self.start_light()

    def start_light(self) -> None:
        if self.busy:
            return
        photos = self._photos_cache
        if photos is None:
            photos = self._photos()
        if not photos:
            self.win.toast("先选一张照片", "warn")
            return
        out_dir, where, subdir = self._output_plan(photos)
        self._where = where
        method = self._method()
        self._last_mode = "light"
        self.win.set_status("正在找水印…", "accent")
        total = len(photos)
        use_tiled = self.seg_method.value() == "tiled"
        gps = bool(self.sw_gps.isChecked())
        overwrite = len(photos) == 1

        def work(handle):
            def prog(index, count, path):
                handle.report((index, count, os.path.basename(path)))

            if use_tiled:
                result = wm_svc.run_tiled(
                    photos, out_dir=None, subdir=subdir, strip_gps=gps,
                    cancel=handle.cancel, on_progress=prog)
            else:
                result = wm_svc.run_light(
                    photos, out_dir=None, subdir=subdir, method=method,
                    strip_gps=gps, overwrite=overwrite,
                    cancel=handle.cancel, on_progress=prog)
            return result

        self._run(work, name="watermark-light")

    def start_light_boxes(self) -> None:
        if self.busy:
            return
        if not self.boxes:
            self.win.toast("先在右边预览上拖框选水印区", "warn")
            return
        photos = self._photos_cache
        if photos is None:
            photos = self._photos()
        if not photos:
            self.win.toast("先选一张照片", "warn")
            return
        out_dir, where, subdir = self._output_plan(photos)
        self._where = where
        self._last_mode = "light"
        self.win.set_status("正在处理框内水印…", "accent")
        boxes = list(self.boxes)
        gps = bool(self.sw_gps.isChecked())
        overwrite = len(photos) == 1

        def work(handle):
            def prog(index, count, path):
                handle.report((index, count, os.path.basename(path)))

            return wm_svc.run_light_boxes(
                photos, boxes, out_dir=None, subdir=subdir, strip_gps=gps,
                overwrite=overwrite, cancel=handle.cancel, on_progress=prog)

        self._run(work, name="watermark-light-box")

    def start(self) -> None:
        if self.busy:
            return
        self._fallback_pending = False
        photos = self._photos_cache
        if photos is None:
            photos = self._photos()
        if not photos:
            self.win.toast("先选一张照片", "warn")
            return
        box = list(self.boxes) or [self._box()]
        out_dir, where, subdir = self._output_plan(photos)
        self._where = where
        for key in ("left", "top", "width", "height"):
            self.settings["wm_" + key] = self.vars[key].text()
        self.settings["wm_subdir"] = bool(self.sw_subdir.isChecked())
        self.settings["wm_strip_gps"] = bool(self.sw_gps.isChecked())
        self.settings.save()
        method = self._method()
        self._last_mode = "box"
        self.win.set_status("正在整块补图…", "accent")
        gps = bool(self.sw_gps.isChecked())

        def work(handle):
            def prog(index, count, path):
                handle.report((index, count, os.path.basename(path)))

            return wm_svc.run_fill(
                photos, box, out_dir=None, subdir=subdir, method=method,
                strip_gps=gps, cancel=handle.cancel, on_progress=prog)

        self._run(work, label="补图中…", name="watermark-fill")

    def on_done(self, result, where: str) -> None:
        self._handle = None
        self._lock(False)
        if self._fallback_pending:
            self._fallback_pending = False
            if not (result.get("clean") or result.get("partial")):
                self.boxes = []
                self._auto_boxes = False
                self._update_box_hint()
                self._paint_status("框里没找到水印，已改按整张自动找")
                self.win.log("框里没找到可处理的水印，已改按整张自动找…", "info")
                self.start_light()
                return
        done = result.get("done", 0)
        skipped = result.get("skipped", 0)
        failed = result.get("failed") or []
        self.win.set_status("引擎就绪", "green")
        parts = [f"完成 {done} 张"]
        if skipped:
            parts.append(f"跳过 {skipped} 张（已处理过）")
        if failed:
            parts.append(f"失败 {len(failed)} 张")
            self.win.log(f"去水印失败 {len(failed)} 张：{failed[0][0]}", "warn")
        counts = {k: result.get(k, 0) for k in
                  ("clean", "partial", "unchanged", "rejected")}
        if any(counts.values()):
            bits = []
            if counts["clean"]:
                bits.append(f"干净 {counts['clean']} 张")
            if counts["partial"]:
                bits.append(f"解不彻底 {counts['partial']} 张")
            if counts["unchanged"]:
                bits.append(f"未找到 {counts['unchanged']} 张")
            if counts["rejected"]:
                bits.append(f"拒绝 {counts['rejected']} 张")
            parts.append("、".join(bits))
        share = result.get("template_share") or 0.0
        if share:
            parts.append(f"同款模板覆盖 {share:.0%}")
        if any(counts.values()):
            shown = 0
            for row in result.get("results") or []:
                try:
                    path, status, detail = row
                except Exception:
                    continue
                if status == "clean" and "拒绝" not in str(detail):
                    continue
                if shown >= 8:
                    break
                self.win.log(f"去水印[{status}] {os.path.basename(path)}：{detail}",
                             "warn")
                shown += 1
        photos = self._photos_cache or []
        got = (result.get("leftover") or {}).get(str(photos[0])) if photos else None
        if got and not self.boxes:
            self.boxes = [tuple(float(v) for v in b) for b in got]
            self._auto_boxes = True
            self._update_box_hint()
            parts.append(f"已框出 {len(self.boxes)} 处残留")
            self.win.log(f"已把 {len(self.boxes)} 处残留框在预览上，"
                         "再点一次「一键去水印」只会动这些框", "info")
        text = " · ".join(parts)
        self._paint_status(f"{text} → {where}")
        self.win.log(f"去水印{text}，输出：{where}",
                     "warn" if failed else "ok")
        if result.get("report"):
            self.win.log(f"逐张报告：{result['report']}", "ok")
        self.win.toast(text, "warn" if failed else "ok")
        if done and self._last_mode in ("light", "box"):
            self._show_result_compare(photos[0] if photos else None)

    # ------------------------------------------------------------ 结果对比
    def _show_result_compare(self, src) -> None:
        """处理完直接把结果读进预览区做滑动对比，不再弹窗打断。"""
        if not src or self._preview_img is None:
            return
        _out_dir, subdir = self._last_out
        try:
            after = wm_svc.output_path_of(src, subdir=subdir)
        except Exception:
            after = None
        if not after:
            return
        try:
            with Image.open(after) as im:
                thumb = ImageOps.exif_transpose(im).convert("RGB").copy()
            thumb.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
            after_img = pil_to_qimage(thumb)
        except Exception as exc:
            self.win.log(f"结果预览读取失败：{exc}", "warn")
            return
        self._after_path = Path(after)
        self.canvas.set_images(self._preview_img, after_img)
        self.seg_view.set_value("split")
        self.seg_view.setVisible(True)
        self._view_changed("split")
        self.btn_open_out.setVisible(True)
        self.btn_compare.setVisible(True)

    def _open_output(self) -> None:
        if self._after_path is not None:
            self.win.reveal_file(str(self._after_path))

    def _open_preview_dialog(self) -> None:
        photos = self._photos_cache or []
        if not photos or self._after_path is None:
            return
        note = "拖动中线看差异"
        try:
            dlg = LightPreviewDialog(self.win, photos[0], str(self._after_path), note)
            dlg.show()
            self._preview_dlg = dlg
        except Exception as exc:
            self.win.log(f"前后对照打开失败：{exc}", "warn")

    def _show_light_preview(self, where: str, done: int) -> None:
        """保留旧入口：打开大图对比窗。"""
        self._open_preview_dialog()

    # ------------------------------------------------------------ 主题
    def refresh_theme(self) -> None:
        try:
            self.hq_hint.setProperty("tone", "muted" if self.hq_ready else "faint")
            self.hq_hint.style().unpolish(self.hq_hint)
            self.hq_hint.style().polish(self.hq_hint)
        except Exception:
            pass
        self.canvas.update()
