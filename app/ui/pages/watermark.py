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
from PySide6.QtGui import QColor, QFont, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                               QLineEdit, QScrollArea, QSlider, QVBoxLayout,
                               QWidget)

from ...core.thumbnails import pil_to_qimage
from ...services import watermark as wm_svc
from .. import icons, theme
from ..imageview import SplitPane
from ..widgets import (Button, Card, ElidedLabel, IconButton, IconLabel,
                       Segmented, ToggleSwitch, add_shadow, make_divider,
                       make_label, section_header)
from .base import Page, make_header
from .light_preview import LightPreviewDialog

_PHOTO_EXT = {str(e).lower() for e in models.PHOTO_EXT}
_SUPPORTED_EXT = _PHOTO_EXT | {".pdf"}


class _PreviewCanvas(SplitPane):
    """预览画布：空态拖放区 + 滑动对比 + 框选 + 画笔掩膜 + 缩放平移 + 处理中遮罩。"""

    dropped = Signal(str)
    multi_dropped = Signal(list)
    browse_requested = Signal()

    def __init__(self, page):
        super().__init__(placeholder="", zoom_enabled=True, pan_enabled=True,
                         editable_boxes=True, box_provider=lambda: page.boxes,
                         box_labels=True)
        self.page = page
        self.setAcceptDrops(True)
        self.setMinimumHeight(340)
        self.set_darkroom(True)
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
        if hasattr(self.page, "_place_floating_dock"):
            self.page._place_floating_dock()

    # ------------------------------------------------------------ 拖放
    @staticmethod
    def _local_images(mime) -> list[str]:
        if mime is None or not mime.hasUrls():
            return []
        found: list[str] = []
        for url in mime.urls():
            if not url.isLocalFile():
                continue
            path = Path(url.toLocalFile())
            if path.is_file() and path.suffix.lower() in _SUPPORTED_EXT:
                found.append(os.path.normpath(str(path)))
        return found

    @classmethod
    def _local_image(cls, mime) -> str:
        items = cls._local_images(mime)
        return items[0] if items else ""

    def dragEnterEvent(self, event):  # noqa: N802
        if self._busy:
            event.ignore()
            return
        if self._local_images(event.mimeData()):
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
        paths = self._local_images(event.mimeData())
        self._drag_over = False
        self.update()
        if not paths or self._busy:
            event.ignore()
            return
        event.acceptProposedAction()
        if len(paths) > 1:
            self.multi_dropped.emit(paths)
        else:
            self.dropped.emit(paths[0])

    # ------------------------------------------------------------ 绘制
    def paint_empty(self, painter: QPainter) -> None:
        p = theme.palette()
        w, h = self.width(), self.height()
        pad_x = min(64, max(24, w * 0.08))
        pad_y = min(56, max(24, h * 0.09))
        rect = QRectF(pad_x, pad_y, max(10, w - pad_x * 2), max(10, h - pad_y * 2))
        if self._drag_over:
            pen = QPen(QColor(p["accent"]), 2.0, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            fill = QColor(p["accent"])
            fill.setAlpha(34)
            painter.setBrush(fill)
        else:
            pen = QPen(QColor(255, 255, 255, 42), 1.4, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(QColor(255, 255, 255, 8))
        painter.drawRoundedRect(rect, 18, 18)

        cx, cy = w / 2, h / 2 - 12
        bubble = 64.0
        painter.setPen(QPen(QColor(p["accent"]), 1.0))
        b_fill = QColor(p["accent"])
        b_fill.setAlpha(46)
        painter.setBrush(b_fill)
        painter.drawRoundedRect(QRectF(cx - bubble / 2, cy - 52, bubble, bubble),
                                18, 18)
        dpr = round(max(1.0, float(self.devicePixelRatioF() or 1.0)), 1)
        pix = icons.icon_pixmap("image", "#9DB2FF", 28, dpr)
        painter.drawPixmap(int(round(cx - 14)), int(round(cy - 34)), pix)

        font = QFont(self.font())
        font.setPixelSize(16)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        painter.setPen(QColor("#E9EDF6"))
        painter.drawText(QRectF(16, cy + 26, w - 32, 26),
                         Qt.AlignmentFlag.AlignCenter,
                         "松开鼠标导入照片" if self._drag_over else "把照片拖入暗房工作台")
        font.setPixelSize(12)
        font.setWeight(QFont.Weight.Normal)
        painter.setFont(font)
        painter.setPen(QColor(233, 237, 246, 130))
        painter.drawText(QRectF(16, cy + 54, w - 32, 20),
                         Qt.AlignmentFlag.AlignCenter,
                         "点击选择 · 拖入图片或 PDF · 支持 Ctrl+V 粘贴截图")

    def paintEvent(self, event):  # noqa: N802
        has_image = self._before is not None and not self._before.isNull()
        if not has_image:
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.fillRect(self.rect(), QColor(theme.palette()["darkroom"]))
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
        overlay = QColor(14, 17, 24, 212)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(overlay)
        painter.drawRect(QRectF(self.rect()))
        cx, cy = self.width() / 2, self.height() / 2 - 14
        r = 18.0
        painter.setPen(QPen(QColor(255, 255, 255, 40), 3.2, Qt.PenStyle.SolidLine,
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
        painter.setPen(QColor("#E9EDF6"))
        painter.drawText(QRectF(0, cy + 26, self.width(), 22),
                         Qt.AlignmentFlag.AlignCenter, self._busy_label)
        elapsed = max(0.0, time.monotonic() - self._started_at)
        font.setPixelSize(12)
        font.setWeight(QFont.Weight.Normal)
        painter.setFont(font)
        painter.setPen(QColor(233, 237, 246, 150))
        sub = f"已用 {elapsed:.0f} 秒 · 可点下方取消" if elapsed >= 1 else "请稍候"
        painter.drawText(QRectF(0, cy + 48, self.width(), 20),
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
    stage_changed = Signal(str)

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
        self._queue: list[str] = []
        self._history: list[tuple[str, object]] = []  # (path, qimage)
        self._detect_on = False
        self.stage_changed.connect(self._on_stage_changed)
        self._build()
        self._install_shortcuts()
        self._update_box_hint()

    # ------------------------------------------------------------ 界面
    def _build(self) -> None:
        st = self.settings
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ---- 顶部极简 48px 暗房工作条（不再用占高度的大标题+副标题）
        topbar = QFrame()
        topbar.setFixedHeight(48)
        topbar.setStyleSheet(
            f"background: {theme.palette()['card']};"
            f"border-bottom: 1px solid {theme.palette()['border_soft']};")
        self._topbar = topbar
        tb = QHBoxLayout(topbar)
        tb.setContentsMargins(16, 0, 12, 0)
        tb.setSpacing(8)
        tb.addWidget(IconLabel("image", "accent", 16))
        self.file_name = ElidedLabel("未选择照片", "fileName")
        tb.addWidget(self.file_name, 0)
        self.file_meta = make_label("", "muted")
        tb.addWidget(self.file_meta)
        tb.addStretch(1)
        self.seg_view = Segmented(
            [("split", "对比"), ("before", "原图"), ("after", "结果")],
            value="split", compact=True, command=self._view_changed)
        self.seg_view.setVisible(False)
        tb.addWidget(self.seg_view)
        self.btn_open_out = Button("输出目录", "ghost", icon="folder-open",
                                   height=28, icon_size=14, command=self._open_output)
        self.btn_open_out.setVisible(False)
        tb.addWidget(self.btn_open_out)
        self.btn_compare = Button("大图", "ghost", icon="compare",
                                  height=28, icon_size=14,
                                  command=self._open_preview_dialog)
        self.btn_compare.setVisible(False)
        tb.addWidget(self.btn_compare)
        self.btn_change = Button("打开照片", "secondary", icon="folder-open",
                                 height=30, icon_size=14, command=self._browse)
        tb.addWidget(self.btn_change)
        self.btn_inspector = Button("", "ghost", icon="settings", height=30,
                                    icon_size=15, command=self._toggle_inspector,
                                    tooltip="展开/收起右侧检查器")
        self.btn_inspector.setFixedWidth(32)
        tb.addWidget(self.btn_inspector)
        outer.addWidget(topbar)

        # ---- 主体：全屏沉浸暗房画布 + 右侧可收起检查器抽屉
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        outer.addLayout(row, 1)

        # 左侧暗房主舞台（画布铺满视口，底部浮出磨砂胶囊工具坞）
        stage = QFrame()
        stage.setObjectName("darkroomFrame")
        st_lay = QVBoxLayout(stage)
        st_lay.setContentsMargins(0, 0, 0, 0)
        st_lay.setSpacing(0)
        row.addWidget(stage, 1)

        self.canvas = _PreviewCanvas(self)
        self.canvas.dropped.connect(self.set_photo)
        self.canvas.multi_dropped.connect(self.set_photos)
        self.canvas.browse_requested.connect(self._browse)
        self.canvas.mask_changed.connect(self._on_mask_changed)
        self.canvas.zoom_changed.connect(self._on_zoom_changed)
        st_lay.addWidget(self.canvas, 1)

        # ---- 底部居中悬浮胶囊工具坞（Floating Pill Dock）
        self.dock = QFrame(self.canvas)
        self.dock.setObjectName("floatingDock")
        self.dock.setFixedHeight(44)
        dk = QHBoxLayout(self.dock)
        dk.setContentsMargins(8, 5, 6, 5)
        dk.setSpacing(2)
        self._tool_btns: dict[str, QPushButton] = {}
        from PySide6.QtWidgets import QButtonGroup, QPushButton
        self._tool_group = QButtonGroup(self)
        self._tool_group.setExclusive(True)
        for key, tip, ic in (
            ("auto", "指针 / 滑动对比", "home"),
            ("box", "框选水印区", "crop"),
            ("brush", "画笔涂抹掩膜", "edit"),
            ("eraser", "橡皮擦", "eraser"),
            ("pan", "抓手平移", "sort"),
        ):
            b = QPushButton(self.dock)
            b.setObjectName("dockBtn")
            b.setCheckable(True)
            b.setFixedSize(34, 34)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setToolTip(tip)
            b.setIcon(icons.icon_qicon(ic, "#E9EDF6", 16))
            from PySide6.QtCore import QSize
            b.setIconSize(QSize(16, 16))
            b.clicked.connect(lambda _=False, k=key: self._pick_dock_tool(k))
            self._tool_group.addButton(b)
            self._tool_btns[key] = b
            dk.addWidget(b)
        self._tool_btns["auto"].setChecked(True)

        # 兼容外部引用 seg_tool
        self.seg_tool = Segmented(
            [("auto", "指针"), ("box", "框选"), ("brush", "画笔"),
             ("eraser", "橡皮"), ("pan", "抓手")],
            value="auto", compact=True, command=self._tool_changed)
        self.seg_tool.setVisible(False)

        sep = QFrame()
        sep.setFixedSize(1, 20)
        sep.setStyleSheet("background: rgba(255,255,255,34);")
        dk.addSpacing(4)
        dk.addWidget(sep)
        dk.addSpacing(4)

        def _dock_action(ic: str, tip: str, cmd):
            b = QPushButton(self.dock)
            b.setObjectName("dockBtn")
            b.setFixedSize(34, 34)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setToolTip(tip)
            b.setIcon(icons.icon_qicon(ic, "#E9EDF6", 15))
            from PySide6.QtCore import QSize
            b.setIconSize(QSize(15, 15))
            b.clicked.connect(lambda _=False: cmd())
            return b

        self.btn_detect = _dock_action("eye", "检测预览：高亮自动识别的水印",
                                       self._toggle_detect_preview)
        dk.addWidget(self.btn_detect)
        self.btn_undo_step = _dock_action("undo", "撤销 (Ctrl+Z)",
                                          self._undo_result)
        self.btn_undo_step.setVisible(False)
        dk.addWidget(self.btn_undo_step)
        self.btn_continue = _dock_action("layers", "继续修补：结果设为新底图",
                                         self._continue_on_result)
        self.btn_continue.setVisible(False)
        dk.addWidget(self.btn_continue)
        self.zoom_label = QPushButton("适应", self.dock)
        self.zoom_label.setObjectName("dockBtn")
        self.zoom_label.setFixedSize(44, 34)
        self.zoom_label.setCursor(Qt.CursorShape.PointingHandCursor)
        self.zoom_label.setToolTip("复位缩放至适应窗口")
        self.zoom_label.clicked.connect(self._reset_canvas_view)
        dk.addWidget(self.zoom_label)
        dk.addSpacing(4)

        self.btn_run = QPushButton("一键去水印", self.dock)
        self.btn_run.setObjectName("dockPrimary")
        self.btn_run.setFixedHeight(34)
        self.btn_run.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_run.setIcon(icons.icon_qicon("sparkles", "#FFFFFF", 15))
        from PySide6.QtCore import QSize
        self.btn_run.setIconSize(QSize(15, 15))
        self.btn_run.clicked.connect(self.start_once)
        dk.addWidget(self.btn_run)

        add_shadow(self.dock, blur=24, dy=6, alpha=110)

        # ---- 悬浮画笔迷你气泡条（仅画笔/橡皮模式浮在工具坞正上方）
        self.brush_wrap = QFrame(self.canvas)
        self.brush_wrap.setObjectName("floatingPop")
        self.brush_wrap.setFixedHeight(38)
        bwl = QHBoxLayout(self.brush_wrap)
        bwl.setContentsMargins(12, 4, 8, 4)
        bwl.setSpacing(8)
        size_tit = make_label("粗细", "muted")
        size_tit.setStyleSheet("color: #CBD5E1; font-size: 12px;")
        bwl.addWidget(size_tit)
        self.brush_slider = QSlider(Qt.Orientation.Horizontal)
        self.brush_slider.setRange(6, 120)
        self.brush_slider.setValue(28)
        self.brush_slider.setFixedWidth(92)
        self.brush_slider.valueChanged.connect(self._brush_size_changed)
        bwl.addWidget(self.brush_slider)
        self.brush_label = make_label("28px", "muted")
        self.brush_label.setFixedWidth(36)
        self.brush_label.setStyleSheet("color: #E9EDF6; font-size: 12px;")
        bwl.addWidget(self.brush_label)
        self.seg_brush_mode = Segmented(
            [("unblend", "保字反解"), ("erase", "擦除物体")],
            value="unblend", compact=True)
        self.seg_brush_mode.setMinimumWidth(self.seg_brush_mode.sizeHint().width())
        self.seg_brush_mode.setStyleSheet(
            "QFrame#segTrack { background: rgba(255,255,255,22); border-radius: 9px; }"
            "QPushButton#segBtn { color: #CBD5E1; background: transparent; border: none; border-radius: 7px; }"
            "QPushButton#segBtn:hover { color: #FFFFFF; background: rgba(255,255,255,18); }"
            "QPushButton#segBtn:checked { color: #FFFFFF; background: #4F6EF7; font-weight: 600; }")
        self.seg_brush_mode.setToolTip(
            "保字反解：浅色半透明反解，保留底下文字且快；\n"
            "擦除物体：整块重画（LaMa 较慢），仅用于非文字区域。")
        bwl.addWidget(self.seg_brush_mode)
        self.btn_clear_mask = Button("清除", "ghost", height=26,
                                     command=self._clear_mask,
                                     tooltip="清空画笔涂抹掩膜")
        self.btn_clear_mask.setStyleSheet("color: #E9EDF6;")
        bwl.addWidget(self.btn_clear_mask)
        add_shadow(self.brush_wrap, blur=20, dy=4, alpha=100)
        self.brush_wrap.setVisible(False)

        # ---- 多图队列条（拖入多张照片时才出现在暗房底边）
        self.queue_bar = QFrame()
        self.queue_bar.setStyleSheet(
            "background: #14171F; border-top: 1px solid rgba(255,255,255,18);")
        qbl = QHBoxLayout(self.queue_bar)
        qbl.setContentsMargins(12, 6, 12, 6)
        qbl.setSpacing(8)
        self.queue_scroll = QScrollArea()
        self.queue_scroll.setWidgetResizable(True)
        self.queue_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.queue_scroll.setFixedHeight(32)
        self.queue_scroll.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.queue_inner = QWidget()
        self.queue_layout = QHBoxLayout(self.queue_inner)
        self.queue_layout.setContentsMargins(0, 0, 0, 0)
        self.queue_layout.setSpacing(6)
        self.queue_layout.addStretch(1)
        self.queue_scroll.setWidget(self.queue_inner)
        qbl.addWidget(self.queue_scroll, 1)
        self.sw_learn_template = ToggleSwitch(
            checked=bool(st.get("wm_learn_template", True)),
            command=lambda v: self._on_switch_changed("learn_template", bool(v)))
        tpl_lab = make_label("跨图模板", "muted")
        tpl_lab.setStyleSheet("color: #CBD5E1; font-size: 12px;")
        qbl.addWidget(tpl_lab)
        qbl.addWidget(self.sw_learn_template)
        self.btn_batch = Button("批量处理", "primary", icon="play", height=28,
                                icon_size=13, command=self.start_batch)
        qbl.addWidget(self.btn_batch)
        qbl.addWidget(IconButton("x", "清空队列", size=26, icon_size=12,
                                 command=self._clear_queue))
        self.queue_bar.setVisible(False)
        st_lay.addWidget(self.queue_bar)

        # ---- 底部极细状态条（26px）
        self._status_bar = QFrame()
        self._status_bar.setFixedHeight(26)
        self._status_bar.setStyleSheet(
            "background: #12151C; border-top: 1px solid rgba(255,255,255,14);")
        sbl = QHBoxLayout(self._status_bar)
        sbl.setContentsMargins(14, 0, 14, 0)
        self.status = ElidedLabel("", "muted")
        self.status.setStyleSheet("color: rgba(233,237,246,150); font-size: 11px;")
        sbl.addWidget(self.status, 1)
        st_lay.addWidget(self._status_bar)

        # ---- 右：轻量可收起检查器抽屉（248px）
        side_wrap = QScrollArea()
        side_wrap.setFixedWidth(248)
        side_wrap.setWidgetResizable(True)
        side_wrap.setFrameShape(QFrame.Shape.NoFrame)
        side_wrap.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        side_wrap.setStyleSheet(
            f"QScrollArea {{ background: {theme.palette()['card']}; "
            f"border-left: 1px solid {theme.palette()['border_soft']}; }}")
        self.side_wrap = side_wrap
        side_card = QWidget()
        s = QVBoxLayout(side_card)
        s.setContentsMargins(16, 16, 16, 16)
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
        self.box_empty = make_label("未框选或涂抹 · 默认自动识别整张",
                                    "muted", wrap=True)
        self.box_empty.setToolTip("在画布上选「框选」或「画笔」工具可指定局部；右键框可删除")
        s.addWidget(self.box_empty)
        self.mask_hint = make_label("", "accent", wrap=True)
        self.mask_hint.setVisible(False)
        s.addWidget(self.mask_hint)
        self.box_list_layout = QVBoxLayout()
        self.box_list_layout.setContentsMargins(0, 0, 0, 0)
        self.box_list_layout.setSpacing(6)
        s.addLayout(self.box_list_layout)
        self.btn_clear_boxes = Button("清空区域", "ghost", height=28, icon_size=13,
                                      command=self._clear_boxes)
        self.btn_clear_boxes.setVisible(False)
        s.addWidget(self.btn_clear_boxes, 0, Qt.AlignmentFlag.AlignLeft)
        s.addWidget(self._switch_row(
            "换图保留上次框", "",
            bool(st.get("wm_keep_boxes", False)), self._on_switch_changed, "keep_boxes"))
        s.addSpacing(12)
        s.addWidget(make_divider())
        s.addSpacing(14)

        # 处理方式：2×2 图形化磁贴
        s.addWidget(section_header("处理方式", "sparkles"))
        s.addSpacing(8)
        self.hq_ready = bool(wm_svc.lama_available())
        saved_m = self._saved_method()
        self.seg_method = Segmented(
            [("auto", "自动"), ("hq", "LaMa"), ("pm", "纹理"), ("tiled", "平铺")],
            value=saved_m, compact=True, command=self._method_changed)
        self.seg_method.setVisible(False)
        m_grid = QGridLayout()
        m_grid.setContentsMargins(0, 0, 0, 0)
        m_grid.setSpacing(8)
        self._method_tiles: dict[str, QFrame] = {}
        for idx, (m_key, m_label, m_ic) in enumerate((
            ("auto", "自动", "bolt"),
            ("hq", "LaMa", "sparkles"),
            ("pm", "纹理", "layers"),
            ("tiled", "平铺", "crop"),
        )):
            tile = QFrame()
            tile.setObjectName("methodTile")
            tile.setCursor(Qt.CursorShape.PointingHandCursor)
            tile.setFixedHeight(58)
            tl = QVBoxLayout(tile)
            tl.setContentsMargins(8, 8, 8, 6)
            tl.setSpacing(4)
            tl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            tl.addWidget(IconLabel(m_ic, "accent" if m_key == saved_m else "text_dim", 17),
                         0, Qt.AlignmentFlag.AlignCenter)
            tl.addWidget(make_label(m_label, "muted"), 0, Qt.AlignmentFlag.AlignCenter)
            tile.setProperty("active", m_key == saved_m)
            tile.mousePressEvent = lambda _e, k=m_key: self._pick_method_tile(k)  # type: ignore[method-assign]
            self._method_tiles[m_key] = tile
            m_grid.addWidget(tile, idx // 2, idx % 2)
        s.addLayout(m_grid)
        s.addSpacing(6)
        self.hq_hint = make_label(wm_svc.lama_status(), "muted", wrap=True)
        s.addWidget(self.hq_hint)
        s.addSpacing(10)

        # ---- 隐私打码（离线马赛克/模糊/涂黑，作用于框选或画笔掩膜）
        s.addSpacing(12)
        s.addWidget(make_divider())
        s.addSpacing(14)
        s.addWidget(section_header("隐私打码", "shield"))
        s.addSpacing(8)
        priv_row = QHBoxLayout()
        priv_row.setSpacing(6)
        self.btn_mosaic = Button("马赛克", "secondary", height=28,
                                 command=lambda: self.start_privacy_redact("mosaic"),
                                 tooltip="对框选或画笔涂抹区域打马赛克")
        self.btn_blur = Button("模糊", "secondary", height=28,
                               command=lambda: self.start_privacy_redact("blur"),
                               tooltip="对框选或画笔涂抹区域高斯模糊")
        self.btn_solid = Button("涂黑", "secondary", height=28,
                                command=lambda: self.start_privacy_redact("solid"),
                                tooltip="对框选或画笔涂抹区域纯黑遮盖")
        for b in (self.btn_mosaic, self.btn_blur, self.btn_solid):
            priv_row.addWidget(b, 1)
        s.addLayout(priv_row)

        # ---- PDF 文档工具（仅打开 PDF 时显现）
        self.pdf_section = QWidget()
        pl = QVBoxLayout(self.pdf_section)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.setSpacing(8)
        pl.addSpacing(12)
        pl.addWidget(make_divider())
        pl.addSpacing(10)
        pl.addWidget(section_header("PDF 文档", "document"))
        self.pdf_info_label = make_label("", "muted", wrap=True)
        pl.addWidget(self.pdf_info_label)
        self.btn_pdf_wm = Button("整份 PDF 去水印", "primary", icon="sparkles",
                                 height=32, command=self.start_pdf_watermark)
        pl.addWidget(self.btn_pdf_wm)
        self.btn_pdf_pii = Button("自动脱敏敏感信息", "secondary", icon="shield",
                                  height=32, command=self.start_pdf_redact,
                                  tooltip="离线识别手机号/身份证/邮箱/银行卡/IP 并底层永久涂黑")
        pl.addWidget(self.btn_pdf_pii)
        self.pdf_section.setVisible(False)
        s.addWidget(self.pdf_section)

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
        if desc:
            lab = make_label(desc, "muted", wrap=True)
            box.setToolTip(desc)
            col.addWidget(lab)
        row.addLayout(col, 1)
        sw = ToggleSwitch(checked=value)
        if command is not None:
            sw.toggled.connect(lambda v, k=key: command(k, bool(v)))
        row.addWidget(sw, 0, Qt.AlignmentFlag.AlignVCenter)
        if key == "subdir":
            self.sw_subdir = sw
        elif key == "gps":
            self.sw_gps = sw
        elif key == "keep_boxes":
            self.sw_keep_boxes = sw
        return box

    def _on_switch_changed(self, key: str, value: bool) -> None:
        if key == "subdir":
            self.settings["wm_subdir"] = value
        elif key == "gps":
            self.settings["wm_strip_gps"] = value
        elif key == "keep_boxes":
            self.settings["wm_keep_boxes"] = value
        elif key == "learn_template":
            self.settings["wm_learn_template"] = value
        try:
            self.settings.save()
        except Exception:
            pass

    def _install_shortcuts(self) -> None:
        def bind(seq: str, fn) -> None:
            sc = QShortcut(QKeySequence(seq), self)
            sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            sc.activated.connect(fn)

        bind("[", lambda: self.brush_slider.setValue(
            max(self.brush_slider.minimum(), self.brush_slider.value() - 6)))
        bind("]", lambda: self.brush_slider.setValue(
            min(self.brush_slider.maximum(), self.brush_slider.value() + 6)))
        bind("Ctrl+Z", self._undo_result)
        bind("Ctrl+V", self._paste_from_clipboard)
        bind("Ctrl+C", self._copy_result_to_clipboard)

    def _paste_from_clipboard(self) -> None:
        """Ctrl+V：从剪贴板粘贴截图或图片路径，直接导入暗房工作台。"""
        from PySide6.QtWidgets import QApplication
        import tempfile
        cb = QApplication.clipboard()
        if cb is None:
            return
        mime = cb.mimeData()
        if mime is not None and mime.hasUrls():
            for url in mime.urls():
                if url.isLocalFile():
                    p = Path(url.toLocalFile())
                    if p.is_file() and p.suffix.lower() in _SUPPORTED_EXT:
                        self.set_photo(str(p))
                        self.win.toast(f"已粘贴：{p.name}", "ok")
                        return
        img = cb.image()
        if img is not None and not img.isNull():
            tmp_dir = Path(tempfile.gettempdir()) / "FileCompare_clipboard"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            target = tmp_dir / f"paste_{stamp}.png"
            if img.save(str(target), "PNG"):
                self.set_photo(str(target))
                self.win.toast("已从剪贴板导入截图", "ok")
                return
        text = (cb.text() or "").strip().strip('"')
        if text:
            p = Path(text)
            if p.is_file() and p.suffix.lower() in _SUPPORTED_EXT:
                self.set_photo(str(p))
                self.win.toast(f"已粘贴：{p.name}", "ok")

    def _copy_result_to_clipboard(self) -> None:
        """Ctrl+C：复制当前处理结果图到剪贴板（无结果则复制当前底图）。"""
        from PySide6.QtWidgets import QApplication
        cb = QApplication.clipboard()
        if cb is None:
            return
        img = self.canvas.after_image() or self.canvas.before_image()
        if img is None or img.isNull():
            return
        cb.setImage(img)
        label = "已复制处理结果到剪贴板" if self.canvas.after_image() is not None else "已复制当前图片到剪贴板"
        self.win.toast(label, "ok")

    def _on_stage_changed(self, text: str) -> None:
        if self.busy and text:
            self.canvas._busy_label = text
            self.canvas.update()
            self._paint_status(text)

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

    # ------------------------------------------------------------ 工具条 / 画笔 / 队列
    def _toggle_inspector(self) -> None:
        if hasattr(self, "side_wrap"):
            self.side_wrap.setVisible(self.side_wrap.isHidden())

    def _pick_dock_tool(self, key: str) -> None:
        if hasattr(self, "seg_tool"):
            self.seg_tool.set_value(key)
        self._tool_changed(key)

    def _pick_method_tile(self, key: str) -> None:
        self.seg_method.set_value(key)
        for mk, tile in getattr(self, "_method_tiles", {}).items():
            active = (mk == key)
            tile.setProperty("active", active)
            tile.style().unpolish(tile)
            tile.style().polish(tile)
            for lbl in tile.findChildren(IconLabel):
                lbl.set_color("accent" if active else "text_dim")
        self._method_changed(key)

    def _place_floating_dock(self) -> None:
        if not hasattr(self, "dock") or not hasattr(self, "canvas"):
            return
        cw, ch = self.canvas.width(), self.canvas.height()
        if cw <= 0 or ch <= 0:
            return
        dw = self.dock.sizeHint().width()
        dh = self.dock.height()
        self.dock.resize(dw, dh)
        dx = max(8, (cw - dw) // 2)
        dy = max(8, ch - dh - 18)
        self.dock.move(dx, dy)
        self.dock.raise_()
        if hasattr(self, "brush_wrap") and self.brush_wrap.isVisible():
            bw = self.brush_wrap.sizeHint().width()
            bh = self.brush_wrap.height()
            self.brush_wrap.resize(bw, bh)
            bx = max(8, (cw - bw) // 2)
            by = max(8, dy - bh - 10)
            self.brush_wrap.move(bx, by)
            self.brush_wrap.raise_()

    def _tool_changed(self, value: str) -> None:
        v = str(value)
        self.canvas.set_tool(v)
        if hasattr(self, "_tool_btns") and v in self._tool_btns:
            self._tool_btns[v].setChecked(True)
        self.brush_wrap.setVisible(v in ("brush", "eraser"))
        self._place_floating_dock()

    def _brush_size_changed(self, value: int) -> None:
        self.canvas.set_brush_size(int(value))
        self.brush_label.setText(f"{int(value)}px")

    def _clear_mask(self) -> None:
        self.canvas.clear_mask()

    def _on_mask_changed(self, has_mask: bool) -> None:
        self.mask_hint.setVisible(bool(has_mask))
        if has_mask:
            self.mask_hint.setText("已涂抹掩膜 · 点击「一键去水印」将按画笔区域修复")
            self.box_empty.setVisible(False)
        else:
            self.box_empty.setVisible(len(self.boxes) == 0)

    def _on_zoom_changed(self, scale: float) -> None:
        if self.canvas.zoom <= 0:
            self.zoom_label.setText("适应")
        else:
            self.zoom_label.setText(f"{int(round(scale * 100))}%")

    def _reset_canvas_view(self) -> None:
        self.canvas.reset_view()
        self.zoom_label.setText("适应")

    def _toggle_detect_preview(self) -> None:
        if self._detect_on:
            self._detect_on = False
            self.canvas.set_overlay_mask(None)
            self.btn_detect.setToolTip("检测预览：高亮自动识别出的浅色水印范围")
            return
        photos = self._photos_cache or self._photos()
        if not photos:
            self.win.toast("先选一张照片", "warn")
            return
        target = photos[0]
        self.btn_detect.setEnabled(False)
        self._paint_status("正在检测浅色水印…")

        def work(_h):
            return wm_svc.detect_preview(target)

        def ok(info):
            self.btn_detect.setEnabled(True)
            if info.get("found") and info.get("mask") is not None:
                self._detect_on = True
                self.canvas.set_overlay_mask(info["mask"])
                self.btn_detect.setToolTip("隐藏检测预览")
                ratio = float(info.get("ratio", 0.0))
                tint = info.get("tint") or "浅色"
                self._paint_status(f"检测到 {tint} 水印（约 {ratio:.1%}）· 再次点击可隐藏")
            else:
                self._detect_on = False
                self.canvas.set_overlay_mask(None)
                self._paint_status("未检测到明显浅色水印")
                self.win.toast("未检测到明显浅色水印，可用画笔或框选手动指定", "info")

        def fail(exc, _tb):
            self.btn_detect.setEnabled(True)
            self._paint_status(f"检测预览失败：{exc}")

        self.win.runner.submit(work, on_ok=ok, on_err=fail, name="wm-detect-preview")

    def set_photos(self, paths: list[str]) -> None:
        clean = [os.path.normpath(str(p)) for p in paths if p and Path(p).is_file()]
        if not clean:
            return
        self._queue = clean
        self._rebuild_queue_bar()
        self.set_photo(clean[0])

    def _clear_queue(self) -> None:
        self._queue = []
        self._rebuild_queue_bar()

    def _rebuild_queue_bar(self) -> None:
        while self.queue_layout.count():
            item = self.queue_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        show = len(self._queue) > 1
        self.queue_bar.setVisible(show)
        if not show:
            return
        current = str(self._preview_path) if self._preview_path else ""
        for p in self._queue[:30]:
            name = Path(p).name
            short = name if len(name) <= 18 else name[:15] + "…"
            kind = "soft" if os.path.normpath(p) == os.path.normpath(current) else "ghost"
            btn = Button(short, kind, height=26, command=lambda path=p: self._pick_queue_item(path))
            btn.setToolTip(p)
            self.queue_layout.addWidget(btn)
        if len(self._queue) > 30:
            self.queue_layout.addWidget(make_label(f"+{len(self._queue) - 30}", "muted"))
        self.queue_layout.addStretch(1)
        self.btn_batch.setText(f"批量处理 ({len(self._queue)})")

    def _pick_queue_item(self, path: str) -> None:
        self.set_photo(path)
        self._rebuild_queue_bar()

    def _undo_result(self) -> None:
        if not self._history:
            return
        prev_path, prev_img = self._history.pop()
        self._preview_img = prev_img
        self._preview_path = Path(prev_path)
        self._reset_result()
        self.canvas.set_before(prev_img)
        self.btn_undo_step.setVisible(bool(self._history))
        self._paint_status("已撤销到上一版本")

    def _continue_on_result(self) -> None:
        if self._after_path is None or not self._after_path.is_file():
            return
        if self._preview_path is not None and self._preview_img is not None:
            self._history.append((str(self._preview_path), self._preview_img))
            if len(self._history) > 10:
                self._history.pop(0)
        self.btn_undo_step.setVisible(bool(self._history))
        self.path_edit.setText(str(self._after_path))
        self._photos_cache = [self._after_path]
        self._reset_result()
        self._load_preview()
        self._redraw()
        self._paint_status("已将结果设为底图，可继续框选或画笔修补")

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
        keep_boxes = (hasattr(self, "sw_keep_boxes")
                      and bool(self.sw_keep_boxes.isChecked()))
        same_photo = (self._preview_path is not None
                      and os.path.normpath(str(self._preview_path)) == path)
        if not same_photo:
            self._history.clear()
            self.btn_undo_step.setVisible(False)
            self._detect_on = False
            self.btn_detect.setToolTip("检测预览：高亮自动识别出的浅色水印范围")
            if self._auto_boxes or not keep_boxes:
                self.boxes = []
                self._auto_boxes = False
                self._remember_boxes()
                self._update_box_hint()
        self.canvas.clear_mask()
        self.canvas.set_overlay_mask(None)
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
        patterns = " ".join("*" + e for e in sorted(_SUPPORTED_EXT))
        chosen, _ = QFileDialog.getOpenFileNames(
            self, "选择要处理的照片或 PDF（可多选）", initial,
            f"照片与 PDF ({patterns});;所有文件 (*.*)")
        if chosen:
            if len(chosen) > 1:
                self.set_photos(chosen)
            else:
                self.set_photo(chosen[0])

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
        if self.win.width() < 1180 and not self.win._sidebar_collapsed:
            self.win.set_sidebar_collapsed(True)
        self._place_floating_dock()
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
        self.btn_continue.setVisible(False)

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
        is_pdf = first.suffix.lower() == ".pdf"
        if hasattr(self, "pdf_section"):
            self.pdf_section.setVisible(is_pdf)
        if is_pdf:
            try:
                pages = wm_svc.pdf_page_count(first)
                arr = wm_svc.render_pdf_page(first, 0, dpi=140)
                thumb = Image.fromarray(arr, "RGB")
                size = thumb.size
                thumb.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
                self._preview_img = pil_to_qimage(thumb)
                self._preview_path = first
                self.canvas.set_before(self._preview_img)
                if hasattr(self, "pdf_info_label"):
                    self.pdf_info_label.setText(f"共 {pages} 页 · 当前预览第 1 页")
                self.file_name.set_full_text(first.name)
                self.file_meta.setText(f"PDF · {pages} 页")
                self._status_body = "点击「一键去水印」处理整份 PDF，或右侧自动脱敏敏感信息"
            except Exception as exc:
                self._preview_img = None
                self._preview_path = None
                self.canvas.set_before(None)
                self.file_name.set_full_text(first.name)
                self.file_meta.setText("PDF 读不出来")
                self._status_body = f"PDF 读取失败：{exc}"
            return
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
        wm_svc.set_stage_callback(lambda msg: self.stage_changed.emit(msg))
        hint = self._warm_hint()
        if hint:
            self._paint_status(hint)
            self.win.log(f"去水印：{hint}…", "info")

        def ok(result):
            wm_svc.set_stage_callback(None)
            self.on_done(result, self._where)

        def fail(exc, _tb):
            wm_svc.set_stage_callback(None)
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
        photos = self._photos_cache or self._photos()
        if photos and photos[0].suffix.lower() == ".pdf":
            self.start_pdf_watermark()
            return
        if self.canvas.has_mask():
            self._fallback_pending = False
            self.start_mask()
            return
        self._fallback_pending = bool(self.boxes)
        if self.boxes:
            self.start_light_boxes()
        else:
            self.start_light()

    def start_pdf_watermark(self) -> None:
        if self.busy:
            return
        photos = self._photos_cache or self._photos()
        if not photos or photos[0].suffix.lower() != ".pdf":
            self.win.toast("请先打开一份 PDF 文件", "warn")
            return
        src = photos[0]
        subdir = bool(self.sw_subdir.isChecked())
        self._lock(True, "PDF 逐页去水印…")
        self.win.set_status("正在处理 PDF 水印…", "accent")

        def work(handle):
            def prog(idx, total, msg):
                self.stage_changed.emit(f"正在去水印 {msg}…")
                handle.report((idx, total, msg))

            return wm_svc.run_pdf_watermark(
                src, dpi=150, subdir=subdir, cancel=handle.cancel,
                on_progress=prog)

        def ok(res):
            self._handle = None
            self._lock(False)
            self.win.set_status("引擎就绪", "green")
            if res.get("cancelled"):
                self._paint_status("已取消 PDF 去水印")
                return
            out = res.get("output")
            if res.get("done") and out:
                self._after_path = Path(out)
                self.btn_open_out.setVisible(True)
                msg = (f"PDF 完成：{res.get('pages', 0)} 页"
                       f"（去水印 {res.get('changed_pages', 0)} 页）→ {Path(out).name}")
                self._paint_status(msg)
                self.win.toast(msg, "ok")
                self.win.log(msg, "ok")
                try:
                    arr = wm_svc.render_pdf_page(out, 0, dpi=140)
                    thumb = Image.fromarray(arr, "RGB")
                    thumb.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
                    self.canvas.set_images(self._preview_img, pil_to_qimage(thumb))
                    self.seg_view.set_value("split")
                    self.seg_view.setVisible(True)
                except Exception:
                    pass
            else:
                err = res.get("error") or "处理失败"
                self._paint_status(f"PDF 处理失败：{err}")
                self.win.toast(err, "warn")

        def fail(exc, _tb):
            self._handle = None
            self._lock(False)
            self.win.set_status("引擎就绪", "green")
            self._paint_status(f"PDF 处理失败：{exc}")

        self._handle = self.win.runner.submit(
            work, on_ok=ok, on_err=fail, on_progress=self.on_progress,
            name="pdf-watermark")

    def start_pdf_redact(self) -> None:
        if self.busy:
            return
        photos = self._photos_cache or self._photos()
        if not photos or photos[0].suffix.lower() != ".pdf":
            self.win.toast("请先打开一份 PDF 文件", "warn")
            return
        src = photos[0]
        subdir = bool(self.sw_subdir.isChecked())
        self._lock(True, "扫描并脱敏敏感信息…")
        self.win.set_status("正在脱敏 PDF…", "accent")

        def work(handle):
            def prog(idx, total, msg):
                self.stage_changed.emit(f"正在脱敏 {msg}…")
                handle.report((idx, total, msg))

            return wm_svc.run_pdf_redact(src, subdir=subdir, on_progress=prog)

        def ok(res):
            self._handle = None
            self._lock(False)
            self.win.set_status("引擎就绪", "green")
            out = res.get("output")
            if res.get("done") and out:
                self._after_path = Path(out)
                self.btn_open_out.setVisible(True)
                n = res.get("redacted", 0)
                msg = (f"PDF 脱敏完成：共清除 {n} 处敏感信息 → {Path(out).name}"
                       if n else "未检测到手机号/身份证/邮箱/银行卡/IP")
                self._paint_status(msg)
                self.win.toast(msg, "ok" if n else "info")
                self.win.log(msg, "ok")
                try:
                    arr = wm_svc.render_pdf_page(out, 0, dpi=140)
                    thumb = Image.fromarray(arr, "RGB")
                    thumb.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
                    self.canvas.set_images(self._preview_img, pil_to_qimage(thumb))
                    self.seg_view.set_value("split")
                    self.seg_view.setVisible(True)
                except Exception:
                    pass
            else:
                err = res.get("error") or "脱敏失败"
                self._paint_status(f"PDF 脱敏失败：{err}")
                self.win.toast(err, "warn")

        def fail(exc, _tb):
            self._handle = None
            self._lock(False)
            self.win.set_status("引擎就绪", "green")
            self._paint_status(f"PDF 脱敏失败：{exc}")

        self._handle = self.win.runner.submit(
            work, on_ok=ok, on_err=fail, on_progress=self.on_progress,
            name="pdf-redact")

    def start_privacy_redact(self, effect: str = "mosaic") -> None:
        if self.busy:
            return
        photos = self._photos_cache or self._photos()
        if not photos or photos[0].suffix.lower() == ".pdf":
            self.win.toast("请先打开一张图片（PDF 请用下方「自动脱敏敏感信息」）", "warn")
            return
        mask = self.canvas.export_mask_bool()
        boxes = list(self.boxes)
        if mask is None and not boxes:
            self.win.toast("请先用画笔涂抹或框选需要打码的区域", "warn")
            return
        src = photos[0]
        subdir = bool(self.sw_subdir.isChecked())
        gps = bool(self.sw_gps.isChecked())
        self._lock(True, "正在隐私打码…")

        def work(_h):
            return wm_svc.run_privacy_redact(
                src, mask=mask, boxes=boxes, effect=effect,
                strength=18, subdir=subdir, strip_gps=gps)

        def ok(res):
            self._handle = None
            self._lock(False)
            out = res.get("output")
            if res.get("done") and out:
                self._after_path = Path(out)
                self.btn_open_out.setVisible(True)
                self.btn_compare.setVisible(True)
                self.btn_continue.setVisible(True)
                try:
                    with Image.open(out) as im:
                        thumb = ImageOps.exif_transpose(im).convert("RGB").copy()
                    thumb.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
                    self.canvas.set_images(self._preview_img, pil_to_qimage(thumb))
                    self.seg_view.set_value("split")
                    self.seg_view.setVisible(True)
                except Exception:
                    pass
                labels = {"mosaic": "马赛克", "blur": "模糊", "solid": "涂黑"}
                msg = f"已{labels.get(effect, '打码')} → {Path(out).name}"
                self._paint_status(msg)
                self.win.toast(msg, "ok")
            else:
                self._paint_status("隐私打码失败")

        def fail(exc, _tb):
            self._handle = None
            self._lock(False)
            self._paint_status(f"隐私打码失败：{exc}")

        self._handle = self.win.runner.submit(
            work, on_ok=ok, on_err=fail, name="privacy-redact")

    def start_mask(self) -> None:
        if self.busy:
            return
        mask = self.canvas.export_mask_bool()
        if mask is None:
            self.win.toast("先用画笔涂抹需要去除的水印区域", "warn")
            return
        photos = self._photos_cache or self._photos()
        if not photos:
            self.win.toast("先选一张照片", "warn")
            return
        out_dir, where, subdir = self._output_plan(photos)
        self._where = where
        method = self._method()
        brush_mode = (self.seg_brush_mode.value()
                      if hasattr(self, "seg_brush_mode") else "unblend")
        self._last_mode = "box"
        self.win.set_status(
            "正在反解画笔区域水印…" if brush_mode == "unblend" else "正在擦除画笔区域…",
            "accent")
        gps = bool(self.sw_gps.isChecked())

        def work(handle):
            def prog(index, count, path):
                handle.report((index, count, os.path.basename(path)))

            return wm_svc.run_mask(
                photos, mask, out_dir=None, subdir=subdir, method=method,
                mode=brush_mode, strip_gps=gps, overwrite=True,
                cancel=handle.cancel, on_progress=prog)

        self._run(work,
                  label="反解水印中…" if brush_mode == "unblend" else "擦除中…",
                  name="watermark-mask")

    def start_batch(self) -> None:
        if self.busy or not self._queue:
            return
        self._fallback_pending = False
        photos = [Path(p) for p in self._queue if Path(p).is_file()]
        if not photos:
            self.win.toast("队列里没有可用照片", "warn")
            return
        out_dir, where, subdir = self._output_plan(photos)
        self._where = where
        method = self._method()
        use_tiled = self.seg_method.value() == "tiled"
        gps = bool(self.sw_gps.isChecked())
        self._last_mode = "light"
        self.win.set_status(f"正在批量处理 {len(photos)} 张…", "accent")

        def work(handle):
            def prog(index, count, path):
                handle.report((index, count, os.path.basename(path)))

            if use_tiled:
                return wm_svc.run_tiled(
                    photos, out_dir=None, subdir=subdir, strip_gps=gps,
                    cancel=handle.cancel, on_progress=prog)
            learn_tpl = (hasattr(self, "sw_learn_template")
                         and bool(self.sw_learn_template.isChecked())
                         and len(photos) >= 2)
            return wm_svc.run_light(
                photos, out_dir=None, subdir=subdir, method=method,
                strip_gps=gps, overwrite=False, learn=learn_tpl,
                cancel=handle.cancel, on_progress=prog)

        self._run(work, label=f"批量处理 {len(photos)} 张…", name="watermark-batch")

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
        method = self._method()
        gps = bool(self.sw_gps.isChecked())
        overwrite = len(photos) == 1

        def work(handle):
            def prog(index, count, path):
                handle.report((index, count, os.path.basename(path)))

            return wm_svc.run_light_boxes(
                photos, boxes, out_dir=None, subdir=subdir, method=method,
                strip_gps=gps, overwrite=overwrite, cancel=handle.cancel,
                on_progress=prog)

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
        self.canvas.set_overlay_mask(None)
        self._detect_on = False
        self.btn_detect.setToolTip("检测预览：高亮自动识别出的浅色水印范围")
        self.canvas.set_images(self._preview_img, after_img)
        self.seg_view.set_value("split")
        self.seg_view.setVisible(True)
        self._view_changed("split")
        self.btn_open_out.setVisible(True)
        self.btn_compare.setVisible(True)
        self.btn_continue.setVisible(True)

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
        p = theme.palette()
        try:
            if hasattr(self, "_topbar"):
                self._topbar.setStyleSheet(
                    f"background: {p['card']};"
                    f"border-bottom: 1px solid {p['border_soft']};")
            if hasattr(self, "side_wrap"):
                self.side_wrap.setStyleSheet(
                    f"QScrollArea {{ background: {p['card']}; "
                    f"border-left: 1px solid {p['border_soft']}; }}")
            self.hq_hint.setProperty("tone", "muted" if self.hq_ready else "faint")
            self.hq_hint.style().unpolish(self.hq_hint)
            self.hq_hint.style().polish(self.hq_hint)
        except Exception:
            pass
        self._place_floating_dock()
        self.canvas.update()
