"""照片去水印页：选一张照片，一键去水印；可拖框只处理局部，更多选项里调档位。"""
from __future__ import annotations

import json
import os
from pathlib import Path

import dedup_models as models
from PIL import Image, ImageOps
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QFileDialog, QGridLayout, QHBoxLayout, QLineEdit,
                               QVBoxLayout, QWidget)

from ...core.thumbnails import pil_to_qimage
from ...services import watermark as wm_svc
from .. import theme
from ..widgets import (Button, Card, IconBubble, PathCard, Segmented,
                       ToggleSwitch, make_divider, make_label, section_header)
from .base import Page, ScrollBody, make_header
from .light_preview import LightPreviewDialog


class _PreviewCanvas(QWidget):
    """预览图 + 区域框：在图上拖框加区域，右键框可删。"""

    def __init__(self, page, parent=None):
        super().__init__(parent)
        self.page = page
        self._image: QImage | None = None
        self._placeholder = "选一张照片，自动预览"
        self._thumb_rect: tuple | None = None
        self._drag_start: QPointF | None = None
        self._drag_cur: QPointF | None = None
        self.setMinimumHeight(260)
        self.setMouseTracking(True)

    def set_image(self, image: QImage | None, placeholder: str = "") -> None:
        self._image = image
        if placeholder:
            self._placeholder = placeholder
        self.update()

    def _canvas_to_box(self, x0, y0, x1, y1):
        if not self._thumb_rect:
            return None
        left, top, width, height = self._thumb_rect
        if width <= 0 or height <= 0:
            return None

        def clamp(v):
            return min(max(v, 0.0), 1.0)

        ax = clamp((x0 - left) / float(width))
        bx = clamp((x1 - left) / float(width))
        ay = clamp((y0 - top) / float(height))
        by = clamp((y1 - top) / float(height))
        return (min(ax, bx), min(ay, by), max(ax, bx), max(ay, by))

    def paintEvent(self, event):  # noqa: N802
        p = theme.palette()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        w, h = max(self.width(), 1), max(self.height(), 1)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(p["card_inset"]))
        painter.drawRoundedRect(QRectF(0, 0, w, h), 10, 10)
        img = self._image
        if img is None or img.isNull():
            self._thumb_rect = None
            painter.setPen(QColor(p["muted"]))
            painter.drawText(QRectF(16, 0, w - 32, h),
                             Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                             self._placeholder)
            painter.end()
            return
        iw, ih = img.width(), img.height()
        scale = min((w - 8) / iw, (h - 8) / ih)
        tw, th = max(1, int(iw * scale)), max(1, int(ih * scale))
        left, top = (w - tw) // 2, (h - th) // 2
        self._thumb_rect = (left, top, tw, th)
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(left, top, tw, th), 8, 8)
        painter.save()
        painter.setClipPath(clip)
        painter.drawImage(QRectF(left, top, tw, th), img)
        painter.restore()

        def draw_box(box, color: str, width_px: float, fill_alpha: int = 0):
            rect = QRectF(left + box[0] * tw, top + box[1] * th,
                          (box[2] - box[0]) * tw, (box[3] - box[1]) * th)
            if fill_alpha:
                c = QColor(color)
                c.setAlpha(fill_alpha)
                painter.setBrush(c)
            else:
                painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(color), width_px))
            painter.drawRect(rect)

        for box in self.page.boxes:
            draw_box(box, "#EB484D", 2, 28)
        if self._drag_start is not None and self._drag_cur is not None:
            box = self._canvas_to_box(self._drag_start.x(), self._drag_start.y(),
                                      self._drag_cur.x(), self._drag_cur.y())
            if box:
                draw_box(box, "#F5B544", 1.5, 20)
        painter.end()

    # ------------------------------------------------------------ 鼠标
    def mousePressEvent(self, event):  # noqa: N802
        pos = event.position()
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_start = pos
            self._drag_cur = pos
            self.update()
        elif event.button() == Qt.MouseButton.RightButton:
            self._remove_at(pos)
        super().mousePressEvent(event)

    def _remove_at(self, pos: QPointF) -> None:
        if not self._thumb_rect:
            return
        left, top, tw, th = self._thumb_rect
        for i in range(len(self.page.boxes) - 1, -1, -1):
            b = self.page.boxes[i]
            rect = QRectF(left + b[0] * tw, top + b[1] * th,
                          (b[2] - b[0]) * tw, (b[3] - b[1]) * th)
            if rect.contains(pos):
                self.page.remove_box(i)
                return

    def mouseMoveEvent(self, event):  # noqa: N802
        if self._drag_start is not None:
            self._drag_cur = event.position()
            self.update()
        elif self._thumb_rect:
            left, top, tw, th = self._thumb_rect
            inside = (left <= event.position().x() <= left + tw
                      and top <= event.position().y() <= top + th)
            self.setCursor(Qt.CursorShape.CrossCursor if inside
                           else Qt.CursorShape.ArrowCursor)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._drag_start is not None:
            start = self._drag_start
            end = event.position()
            self._drag_start = None
            self._drag_cur = None
            box = self._canvas_to_box(start.x(), start.y(), end.x(), end.y())
            if box and (box[2] - box[0]) * (box[3] - box[1]) > 0.0004:
                self.page.add_box(box)
            self.update()
        super().mouseReleaseEvent(event)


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
        self._status_body = "选一张照片，自动预览"
        self._preview_dlg = None
        self._build()
        self._update_box_hint()

    # ------------------------------------------------------------ 界面
    def _build(self) -> None:
        st = self.settings
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.scroll = ScrollBody(self, margins=(32, 24, 32, 20), spacing=14)
        outer.addWidget(self.scroll, 1)
        body = self.scroll.body

        self.btn_run = Button("一键去水印", "primary", icon="sparkles",
                              height=38, icon_size=16, command=self.start_once)
        body.addWidget(make_header(
            "照片去水印",
            "选一张照片，点「一键去水印」：自己找、自己解；"
            "解不净会把残留框好，再点一次。",
            right=self.btn_run))

        self.path_card = PathCard(
            "要处理的照片", "选一张照片，结果存在它旁边",
            button_text="选择照片", icon="image",
            placeholder="选择或粘贴一张照片的完整路径")
        self.path_card.set_text(st.get("wm_photo", ""))
        self.path_card.submitted.connect(self.refresh_preview)
        self.path_card.browse_clicked.connect(self._browse)
        body.addWidget(self.path_card)

        body_row = QHBoxLayout()
        body_row.setSpacing(16)
        body.addLayout(body_row)

        # ---- 左：怎么用 + 更多选项
        card = Card(padding=18)
        d = card.body
        d.setSpacing(0)
        d.addWidget(section_header("怎么用", "image"))
        d.addSpacing(10)
        d.addWidget(make_label(
            "1. 选照片，点右上「一键去水印」\n"
            "2. 解不净会自动把残留框好，再点一次\n"
            "3. 只想处理某一块就拖个框：有框只动框里，\n"
            "   框里什么都没找到时自动退回整张找", "muted", wrap=True))
        d.addSpacing(8)
        self.box_hint = make_label("", "muted", wrap=True)
        d.addWidget(self.box_hint)
        d.addSpacing(10)
        self.btn_more = Button("更多选项", "ghost", icon="chevron-down",
                               height=32, icon_size=14, command=self._toggle_more)
        d.addWidget(self.btn_more, 0, Qt.AlignmentFlag.AlignLeft)

        self.more_body = QWidget()
        md = QVBoxLayout(self.more_body)
        md.setContentsMargins(0, 0, 0, 0)
        md.setSpacing(0)
        md.addSpacing(12)
        md.addWidget(make_divider())
        md.addSpacing(12)
        md.addWidget(section_header("手动指定区域", "crop",
                                    "拖框更直接；这里按预设或百分比指定"))
        md.addSpacing(10)
        preset = st.get("wm_preset", "rb")
        if preset not in self.PRESET_VALUES:
            preset = "rb"
        self.seg_preset = Segmented(
            [("rb", "右下角"), ("lb", "左下角"), ("bottom", "底部整条")],
            value=preset, compact=True, command=self._apply_preset)
        md.addWidget(self.seg_preset, 0, Qt.AlignmentFlag.AlignLeft)
        md.addSpacing(12)
        default = self.PRESET_VALUES.get(preset, self.PRESET_VALUES["rb"])
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(10)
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
            cl.setSpacing(4)
            cl.addWidget(make_label(label, "muted"))
            edit = QLineEdit(str(st.get("wm_" + key, value)))
            edit.setMinimumHeight(32)
            edit.returnPressed.connect(self.refresh_preview)
            cl.addWidget(edit)
            self.vars[key] = edit
            grid.addWidget(cell, idx // 2, idx % 2)
        md.addLayout(grid)
        md.addSpacing(10)

        md.addWidget(self._switch_row(
            "存到「_去水印」子文件夹", "关掉就存在原图旁边，仍不会覆盖原图",
            bool(st.get("wm_subdir", True))))
        md.addSpacing(8)
        md.addWidget(self._switch_row(
            "抹掉 GPS 定位", "输出图不带拍摄地点，其余 EXIF 和 ICC 照旧保留",
            bool(st.get("wm_strip_gps", False))))
        md.addSpacing(10)
        md.addWidget(make_divider())
        md.addSpacing(12)
        md.addWidget(section_header("处理方式", "edit",
                                    "浅色水印一律先反解；这里选“补图”用哪一档"))
        md.addSpacing(10)
        self.hq_ready = bool(wm_svc.lama_available())
        self.seg_method = Segmented(
            [("auto", "自动"), ("hq", "LaMa"), ("pm", "纹理"), ("tiled", "平铺")],
            value=self._saved_method(), compact=True,
            command=self._method_changed)
        md.addWidget(self.seg_method, 0, Qt.AlignmentFlag.AlignLeft)
        md.addSpacing(6)
        self.hq_hint = make_label(wm_svc.lama_status(), "muted", wrap=True)
        md.addWidget(self.hq_hint)
        md.addSpacing(12)
        tools_row = QHBoxLayout()
        tools_row.setSpacing(6)
        tools_row.addWidget(Button("按数值添加", "secondary", height=34,
                                   command=self._add_from_fields))
        tools_row.addWidget(Button("清空区域", "ghost", height=34,
                                   command=self._clear_boxes))
        tools_row.addWidget(Button("存标注框", "ghost", height=34,
                                   command=self._save_boxes_label))
        tools_row.addStretch(1)
        md.addLayout(tools_row)
        md.addSpacing(12)
        self.btn_fill = Button("整块补图（不认浅色）", "secondary", height=34,
                               command=self.start)
        md.addWidget(self.btn_fill, 0, Qt.AlignmentFlag.AlignLeft)
        md.addSpacing(6)
        md.addWidget(make_label(
            "深色/不透明水印（框里认不出浅色）才用这个：整块重画，"
            "纹理会被重建，处理完记得看一眼。", "muted", wrap=True))
        self.more_body.setVisible(False)
        d.addWidget(self.more_body)
        d.addStretch(1)

        # ---- 右：预览
        prev_card = Card(padding=18)
        p = prev_card.body
        p.setSpacing(0)
        p.addWidget(section_header("预览", "image",
                                   "在图上拖框＝只处理框里；不拖就是整张"))
        p.addSpacing(12)
        self.canvas = _PreviewCanvas(self)
        p.addWidget(self.canvas, 1)
        p.addSpacing(8)
        self.status = make_label("", "muted", wrap=True)
        p.addWidget(self.status)

        body_row.addWidget(card, 2)
        body_row.addWidget(prev_card, 3)

        body.addWidget(make_label(
            "只用于处理你自己有版权的照片：补上去的内容来自画面本身，"
            "水印压在主体或文字上时不可能完全无痕，处理完记得看一眼。",
            "faint", wrap=True))
        body.addStretch(1)

        self._paint_status()
        self._lock(False)

    def _switch_row(self, title: str, desc: str, value: bool) -> QWidget:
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
        row.addWidget(sw, 0, Qt.AlignmentFlag.AlignVCenter)
        if title.startswith("存到"):
            self.sw_subdir = sw
        else:
            self.sw_gps = sw
        return box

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
        n = len(self.boxes)
        self.box_hint.setText(
            f"已框 {n} 处 · 再点只处理这些框；框里没东西会自动改整张"
            if n else "未框选 · 点「一键去水印」自动找整张")

    def add_box(self, box) -> None:
        self.boxes.append(tuple(box))
        self._auto_boxes = False
        self._remember_boxes()
        self._update_box_hint()
        self.canvas.update()

    def remove_box(self, index: int) -> None:
        if 0 <= index < len(self.boxes):
            self.boxes.pop(index)
            self._auto_boxes = False
            self._remember_boxes()
            self._update_box_hint()
            self.canvas.update()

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
        self.canvas.update()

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
    def _browse(self) -> None:
        hinted = self.path_card.text().strip().strip('"')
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
        if not chosen:
            return
        self.path_card.set_text(os.path.normpath(chosen))
        self.settings["wm_photo"] = self.path_card.text()
        if self._auto_boxes:
            self.boxes = []
            self._auto_boxes = False
            self._update_box_hint()
        try:
            self.settings.save()
        except Exception:
            pass
        self.refresh_preview()

    def _photos(self) -> list:
        raw = self.path_card.text().strip().strip('"')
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
        self._load_preview()
        self._redraw()

    def _load_preview(self) -> None:
        photos = self._photos_cache or []
        if not photos:
            self._preview_img = None
            self._preview_path = None
            self.canvas.set_image(None, "选一张照片，自动预览")
            return
        first = photos[0]
        try:
            with Image.open(first) as im:
                thumb = ImageOps.exif_transpose(im).convert("RGB").copy()
            thumb.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
            self._preview_img = pil_to_qimage(thumb)
            self._preview_path = first
            self.canvas.set_image(self._preview_img)
        except Exception:
            self._preview_img = None
            self._preview_path = None
            self.canvas.set_image(None, "这张图读不出来，换一张试试")
            return
        self._status_body = f"共 {len(photos):,} 张 · 预览：{Path(first).name}"

    def _redraw(self) -> None:
        self.canvas.update()
        self._paint_status()

    # ------------------------------------------------------------ 档位
    def _toggle_more(self) -> None:
        show = not self.more_body.isVisible()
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
        fill = getattr(self, "btn_fill", None)
        if fill is not None:
            fill.setEnabled(not busy)

    def _route_text(self) -> str:
        seg = getattr(self, "seg_method", None)
        if seg is not None and seg.value() == "tiled":
            return "按周期重建平铺"
        return "自动检测"

    def _paint_status(self, body: str | None = None) -> None:
        if body is not None:
            self._status_body = body
        try:
            self.status.setText(f"{self._route_text()} · {self._status_body}")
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
            self.status.setText(f"处理中 {index:,}/{total:,} · {name}")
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
                self.canvas.update()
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
            self.canvas.update()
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
        if done and self._last_mode == "light":
            self._show_light_preview(where, done)

    def _show_light_preview(self, where: str, done: int) -> None:
        photos = self._photos_cache or []
        if not photos:
            return
        _out_dir, subdir = self._last_out
        try:
            after = wm_svc.output_path_of(photos[0], subdir=subdir)
        except Exception:
            return
        if not after:
            return
        note = f"{done:,} 张已完成" if done > 1 else "1 张已完成"
        try:
            dlg = LightPreviewDialog(self.win, photos[0], after, note)
            dlg.show()
            self._preview_dlg = dlg
        except Exception as exc:
            self.win.log(f"前后对照打开失败：{exc}", "warn")

    # ------------------------------------------------------------ 主题
    def refresh_theme(self) -> None:
        try:
            self.hq_hint.setProperty("tone", "muted" if self.hq_ready else "faint")
            self.hq_hint.style().unpolish(self.hq_hint)
            self.hq_hint.style().polish(self.hq_hint)
        except Exception:
            pass
        self.canvas.update()
