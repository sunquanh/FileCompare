"""图片对比弹窗：左右同步缩放平移、差异热图、差异区域框与悬停数值、导出对比图。"""
from __future__ import annotations

from pathlib import Path

import dedup_core as core
import dedup_models as models
import dedup_photos as photos
from PIL import Image, ImageChops, ImageColor, ImageDraw, ImageOps
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QCursor, QImage, QPen
from PySide6.QtWidgets import (QDialog, QFileDialog, QHBoxLayout,
                               QToolTip, QVBoxLayout, QWidget)

from ...core.constants import DIM_DEFAULT
from ...core.thumbnails import pil_to_qimage
from .. import dialogs, theme
from ..imageview import ImagePane
from ..widgets import Button, Segmented, ToggleSwitch, make_label

MAX_EDGE = 2600


def _load_rgb(path, max_edge: int = MAX_EDGE):
    with Image.open(path) as im:
        img = ImageOps.exif_transpose(im).convert("RGB")
    if max(img.size) > max_edge:
        img.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    return img


def _toggle(parent, text: str) -> tuple[QWidget, ToggleSwitch]:
    box = QWidget(parent)
    row = QHBoxLayout(box)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(6)
    sw = ToggleSwitch()
    row.addWidget(sw)
    lab = make_label(text, "muted")
    row.addWidget(lab)
    return box, sw


class CompareDialog(QDialog):
    """对比保留项（左）与选中的副本（右）。"""

    def __init__(self, win, group, options=None):
        super().__init__(win)
        self.win = win
        self.group = group
        self.options = options
        self.setWindowTitle(f"对比 · {group.kind} · {len(group.items)} 个文件")
        self.setModal(False)
        self.resize(1120, 780)
        self.setMinimumSize(760, 540)

        others = [i for i in range(len(group.items)) if i != group.keep]
        self.right_index = others[0] if others else max(0, len(group.items) - 1)
        self._raw: list = [None, None]
        self._aligned: list = [None, None]
        self._qimg: list = [None, None]
        self._heat: QImage | None = None
        self._dim: QImage | None = None
        self._dim_value = DIM_DEFAULT
        self._heat_on = False
        self._zones_on = False
        self._only_on = False
        self._zone_stats = None
        self._zone_key = None
        self._zone_rects: list = []
        self._load_gen = 0
        self._handle = None

        self._build()
        self._load()

    # ------------------------------------------------------------ 构建
    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 14, 16, 14)
        outer.setSpacing(8)

        head = QHBoxLayout()
        head.setSpacing(12)
        self.title_left = make_label("", "h3")
        self.title_right = make_label("", "h3")
        head.addWidget(self.title_left)
        head.addWidget(make_label("滚轮缩放 · ←→ 切换版本", "faint"))
        head.addSpacing(10)
        self.dim_seg = Segmented(
            [(0.45, "45%"), (0.62, "62%"), (0.80, "80%")],
            value=DIM_DEFAULT, compact=True)
        self.dim_seg.changed.connect(self._set_dim)
        self.dim_seg.setVisible(False)
        head.addWidget(self.dim_seg)
        head.addStretch(1)
        head.addWidget(self.title_right)
        outer.addLayout(head)

        body = QHBoxLayout()
        body.setSpacing(6)
        self.pane_left = ImagePane(self, placeholder="加载中…", checkerboard=True)
        self.pane_right = ImagePane(self, placeholder="加载中…", checkerboard=True)
        self.pane_left.set_overlay(lambda painter, pane: self._paint_overlay(
            painter, pane, 0))
        self.pane_right.set_overlay(lambda painter, pane: self._paint_overlay(
            painter, pane, 1))
        self.pane_right.set_hover_callback(self._hover)
        body.addWidget(self.pane_left, 1)
        body.addWidget(self.pane_right, 1)
        outer.addLayout(body, 1)

        foot = QHBoxLayout()
        foot.setSpacing(8)
        zbox, self.sw_zones = _toggle(self, "差异区域")
        hbox, self.sw_heat = _toggle(self, "差异热图")
        obox, self.sw_only = _toggle(self, "只看差异")
        self.sw_zones.toggled.connect(self._toggle_zones)
        self.sw_heat.toggled.connect(self._toggle_heat)
        self.sw_only.toggled.connect(self._toggle_only)
        self.sw_only.setEnabled(False)
        foot.addWidget(hbox)
        foot.addWidget(zbox)
        foot.addWidget(obox)
        self.meta = make_label("", "muted")
        foot.addWidget(self.meta)
        self.zone_hint = make_label("", "muted")
        foot.addWidget(self.zone_hint)
        foot.addStretch(1)
        for text, cmd, icon in (
                ("关闭", self.close, None),
                ("定位", self._reveal, "folder-open"),
                ("导出对比图", self._export, "save"),
                ("打开", self._open, "open"),
                ("100%", self._actual, None),
                ("适应窗口", self._fit, None)):
            btn = Button(text, "ghost", icon=icon, height=32, icon_size=14,
                         command=cmd)
            foot.addWidget(btn)
        outer.addLayout(foot)

    # ------------------------------------------------------------ 数据
    def pair(self):
        items = self.group.items
        left = items[self.group.keep]
        right = items[min(self.right_index, len(items) - 1)]
        return left, right

    def _load(self) -> None:
        left, right = self.pair()
        self.title_left.setText(f"保留项 · {left.name}")
        self.title_right.setText(f"对比项 · {right.name}")
        self.meta.setText(f"{core.human_size(left.size)} ↔ "
                          f"{core.human_size(right.size)}")
        self._load_gen += 1
        token = self._load_gen
        self._raw = [None, None]
        self._aligned = [None, None]
        self._qimg = [None, None]
        self._heat = None
        self._dim = None
        self._zone_stats = None
        self._zone_key = None
        self._zone_rects = []
        self.zone_hint.setText("")
        self.pane_left.set_image(None)
        self.pane_right.set_image(None)
        self.pane_left.set_placeholder("加载中…")
        self.pane_right.set_placeholder("加载中…")
        self.pane_left.reset_view()
        self.pane_right.reset_view()

        def work(_h):
            return (_load_rgb(left.path), _load_rgb(right.path))

        def done(result):
            if token != self._load_gen:
                return
            lraw, rraw = result
            self._raw = [lraw, rraw]
            left_img, right_img = self._aligned_right()
            self._aligned = [left_img, right_img]
            self._qimg = [pil_to_qimage(left_img), pil_to_qimage(right_img)]
            self._refresh_panes()

        def fail(exc, _tb):
            if token != self._load_gen:
                return
            self.pane_left.set_placeholder("这张图读不出来")
            self.pane_right.set_placeholder("这张图读不出来")
            self.win.log(f"对比加载失败：{exc}", "warn")

        self._handle = self.win.runner.submit(work, on_ok=done, on_err=fail,
                                              name="compare-load")

    def _aligned_right(self):
        """右图等比缩放后居中贴到左图尺寸的黑底上，不拉伸变形。"""
        left, right = self._raw
        if left is None or right is None:
            return None, None
        if right.size == left.size:
            return left, right
        ratio = min(left.width / right.width, left.height / right.height)
        scaled = right.resize(
            (max(1, int(right.width * ratio)),
             max(1, int(right.height * ratio))),
            Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", left.size, (0, 0, 0))
        canvas.paste(scaled, ((left.width - scaled.width) // 2,
                              (left.height - scaled.height) // 2))
        return left, canvas

    # ------------------------------------------------------------ 叠加层
    def _zone_limits(self):
        base = models.PRESETS["standard"]
        ncc = getattr(self.options, "img_ncc", None)
        layout = getattr(self.options, "img_layout", None)
        return (float(base["img_layout"] if layout is None else layout),
                float(base["img_ncc"] if ncc is None else ncc))

    def _zone_maps(self):
        left, right = self._aligned
        if left is None or right is None:
            return None, None, 0, 0
        limits = self._zone_limits()
        cells = photos.zone_shape(left)
        key = (id(left), id(right), limits, cells)
        if self._zone_stats is not None and self._zone_key == key:
            return self._zone_stats
        try:
            color, corr = photos.block_diff_maps(left, right, cells=cells)
        except Exception:
            color, corr = None, None
        self._zone_key = key
        if color is None:
            self._zone_stats = (None, None, 0, 0)
            return self._zone_stats
        color_tol, ncc_tol = limits
        self._zone_stats = (color, corr,
                            int((color > color_tol).sum()),
                            int((corr < ncc_tol).sum()))
        return self._zone_stats

    def _paint_overlay(self, painter, pane: ImagePane, side: int) -> None:
        if side != 1:
            return
        self._zone_rects = []
        if not self._zones_on:
            return
        color, corr, hot_color, hot_corr = self._zone_maps()
        self._zone_rects = []
        if color is None:
            return
        img = self._aligned[1]
        rect = pane.image_rect()
        if img is None or rect.isEmpty():
            return
        rows, cols = color.shape
        color_tol, ncc_tol = self._zone_limits()
        bw = rect.width() / cols
        bh = rect.height() / rows
        for row in range(rows):
            for col in range(cols):
                hot_solid = bool(color[row, col] > color_tol)
                hot_shape = bool(corr[row, col] < ncc_tol)
                if not (hot_solid or hot_shape):
                    continue
                box = QRectF(rect.x() + col * bw, rect.y() + row * bh, bw, bh)
                painter.setPen(QPen(
                    QColor(theme.palette()["red" if hot_solid else "amber"]), 2))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(box)
                self._zone_rects.append(
                    (box, row, col, float(color[row, col]), float(corr[row, col])))

    def _hover(self, x: float, y: float) -> None:
        if not self._zones_on or x < 0:
            QToolTip.hideText()
            return
        for box, row, col, color, corr in reversed(self._zone_rects):
            if box.contains(x, y):
                QToolTip.showText(
                    QCursor.pos(),
                    f"颜色差 {color:.1f} · 细节相关 {corr:.2f}", self.pane_right)
                return
        QToolTip.hideText()

    # ------------------------------------------------------------ 派生图
    def _difference(self) -> QImage | None:
        left, right = self._aligned
        if left is None or right is None:
            return None
        try:
            diff = ImageChops.difference(left.convert("RGB"), right.convert("RGB"))
            gray = diff.convert("L")
            if gray.getextrema()[1] == 0:
                return None  # 两张图逐像素相同，没有热图可画
            # 重压缩造成的差异本身很淡，按 98% 分位归一化后映射成热图
            hist = gray.histogram()
            total = sum(hist) or 1
            acc, scale = 0, 8
            for value, count in enumerate(hist):
                acc += count
                if acc >= total * 0.98:
                    scale = max(value, 8)
                    break
            red, green, blue = [], [], []
            for value in range(256):
                ratio = min(1.0, value / scale)
                red.append(int(255 * min(1.0, ratio * 2.2)))
                green.append(int(255 * max(0.0, (ratio - 0.45) / 0.55)))
                blue.append(0)
            heat = Image.merge("RGB", (gray.point(red), gray.point(green),
                                       gray.point(blue)))
            # 半透明叠加在原图压暗灰阶轮廓上，便于一眼定位差异位置
            base = right.convert("L").convert("RGB").point(lambda v: int(v * 0.38))
            alpha = gray.point(lambda v: min(255, int(min(1.0, v / scale) * 230)))
            blended = Image.composite(heat, base, alpha)
            return pil_to_qimage(blended)
        except Exception:
            return None

    def _dim_outside_zones(self) -> QImage | None:
        left, right = self._aligned
        if left is None or right is None:
            return None
        color, corr, _hot_color, _hot_corr = self._zone_maps()
        if color is None:
            return None
        rows, cols = color.shape
        color_tol, ncc_tol = self._zone_limits()
        base = right.convert("RGB")
        factor = self._dim_value
        dim = base.point(lambda v: int(v * factor))
        cw, ch = base.width / cols, base.height / rows
        for row in range(rows):
            for col in range(cols):
                if not (color[row, col] > color_tol or corr[row, col] < ncc_tol):
                    continue
                box = (int(round(col * cw)), int(round(row * ch)),
                       int(round((col + 1) * cw)), int(round((row + 1) * ch)))
                if box[2] > box[0] and box[3] > box[1]:
                    dim.paste(base.crop(box), box[:2])
        return pil_to_qimage(dim)

    def _refresh_panes(self) -> None:
        self.pane_left.set_image(self._qimg[0])
        right = self._qimg[1]
        if self._heat_on:
            if self._heat is None:
                self._heat = self._difference()
            if self._heat is None:
                # 完全相同时保留原图，避免整块黑屏
                self.zone_hint.setText("两张图逐像素相同，没有差异")
            else:
                right = self._heat
                self.zone_hint.setText("")
        elif self._zones_on and self._only_on:
            if self._dim is None:
                self._dim = self._dim_outside_zones()
            right = self._dim or right
        self.pane_right.set_image(right)
        self.pane_left.update()
        self.pane_right.update()

    # ------------------------------------------------------------ 开关
    def _toggle_zones(self, on: bool) -> None:
        self._zones_on = bool(on)
        self._zone_stats = None
        self._zone_rects = []
        QToolTip.hideText()
        if self._zones_on:
            # 两种叠加同时开会糊成一片，打开方框就收起热图
            if self._heat_on:
                self.sw_heat.set_value(False)
                self._heat_on = False
            self.sw_only.setEnabled(True)
        else:
            if self._only_on:
                self.sw_only.set_value(False)
                self._only_on = False
            self.sw_only.setEnabled(False)
            self.zone_hint.setText("")
        self._sync_dim_seg()
        self._refresh_panes()

    def _toggle_only(self, on: bool) -> None:
        self._only_on = bool(on)
        self._dim = None
        self._sync_dim_seg()
        self._refresh_panes()

    def _toggle_heat(self, on: bool) -> None:
        self._heat_on = bool(on)
        if self._heat_on:
            if self._zones_on:
                self.sw_zones.set_value(False)
                self._zones_on = False
            if self._only_on:
                self.sw_only.set_value(False)
                self._only_on = False
            self.sw_only.setEnabled(False)
            self._sync_dim_seg()
            self.zone_hint.setText("")
        elif self.zone_hint.text() == "两张图逐像素相同，没有差异":
            self.zone_hint.setText("")
        self._refresh_panes()

    def _set_dim(self, value) -> None:
        self._dim_value = float(value)
        self._dim = None
        if self._zones_on and self._only_on:
            self._refresh_panes()

    def _sync_dim_seg(self) -> None:
        self.dim_seg.setVisible(bool(self._zones_on and self._only_on))

    # ------------------------------------------------------------ 交互
    def _fit(self) -> None:
        self.pane_left.set_fit()
        self.pane_right.set_fit()

    def _actual(self) -> None:
        self.pane_left.set_actual()
        self.pane_right.set_actual()

    def _cycle(self, step: int) -> None:
        others = [i for i in range(len(self.group.items))
                  if i != self.group.keep]
        if len(others) < 2:
            return
        try:
            pos = others.index(self.right_index)
        except ValueError:
            pos = 0
        self.right_index = others[(pos + step) % len(others)]
        self._load()

    def _open(self) -> None:
        self.win.open_file(self.pair()[1].path)

    def _reveal(self) -> None:
        self.win.reveal_file(self.pair()[0].path)

    def _rgb(self, color: str):
        try:
            return ImageColor.getrgb(color)
        except Exception:
            return (255, 0, 0)

    def export_snapshot(self, path=None):
        """把左右两张图拼成一张图存下来；开着「差异区域」时把框一起画上。"""
        left, right = self._aligned
        if left is None or right is None:
            return None
        if path is None:
            p0, p1 = self.pair()
            path, _ = QFileDialog.getSaveFileName(
                self, "导出对比图",
                f"对比_{Path(p0.path).stem}_vs_{Path(p1.path).stem}.png",
                "PNG 图片 (*.png);;JPEG 图片 (*.jpg)")
            if not path:
                return None
        try:
            scale = min(1.0, 1200.0 / max(left.width, right.width))
            panels = []
            for image in (left, right):
                size = (max(1, int(image.width * scale)),
                        max(1, int(image.height * scale)))
                panels.append(image if size == image.size else image.resize(
                    size, Image.Resampling.LANCZOS))
            gap = 8
            shot = Image.new("RGB", (panels[0].width + gap + panels[1].width,
                                     max(p.height for p in panels)), (0, 0, 0))
            shot.paste(panels[0], (0, 0))
            offset = panels[0].width + gap
            shot.paste(panels[1], (offset, 0))
            if self._zones_on:
                self._draw_export_zones(shot, panels[1], offset)
            shot.save(path)
        except Exception as exc:
            dialogs.alert(self.win, "导出失败", f"{Path(path).name}\n\n{exc}",
                          icon="warning")
            return None
        return path

    def _draw_export_zones(self, shot, panel, offset: int) -> None:
        color, corr, _hot_color, _hot_corr = self._zone_maps()
        if color is None:
            return
        rows, cols = color.shape
        color_tol, ncc_tol = self._zone_limits()
        draw = ImageDraw.Draw(shot)
        bw, bh = panel.width / cols, panel.height / rows
        p = theme.palette()
        for row in range(rows):
            for col in range(cols):
                solid = bool(color[row, col] > color_tol)
                shape = bool(corr[row, col] < ncc_tol)
                if not (solid or shape):
                    continue
                outline = self._rgb(p["red"] if solid else p["amber"])
                draw.rectangle(
                    (offset + col * bw, row * bh,
                     offset + (col + 1) * bw, (row + 1) * bh),
                    outline=outline, width=2)

    def _export(self) -> None:
        path = self.export_snapshot()
        if path:
            self.win.toast(f"已导出对比图：{Path(path).name}", "ok")
            self.win.log(f"导出对比图：{path}", "info")

    # ------------------------------------------------------------ 键盘
    def keyPressEvent(self, event):  # noqa: N802
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self.close()
            return
        if key == Qt.Key.Key_Left:
            self._cycle(-1)
            return
        if key == Qt.Key.Key_Right:
            self._cycle(1)
            return
        super().keyPressEvent(event)
