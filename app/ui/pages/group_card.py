"""结果分组卡片：头部（类型/版本数/操作）+ 自绘瓦片网格（缩略图、勾选、保留标记）。"""
from __future__ import annotations

import dedup_core as core
from PySide6.QtCore import QPoint, QPointF, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import (QColor, QFont, QFontMetrics, QImage, QPainter,
                           QPainterPath, QPen)
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QMenu, QToolTip,
                               QVBoxLayout, QWidget)

from .. import icons, theme
from ..widgets import Chip, link_button, make_label

TILE_W = 156
THUMB_H = 96
TILE_H = THUMB_H + 56
GAP = 14
THUMB_BOX = (TILE_W * 2, THUMB_H * 2)

KIND_STYLE = {
    core.KIND_EXACT: ("document", "accent", "accent_dim"),
    core.KIND_PHOTO: ("image", "amber", "amber_dim"),
    core.KIND_FORMAT: ("copy", "blue", "blue_dim"),
    core.KIND_VIDEO: ("video", "violet", "violet_dim"),
    core.KIND_AUDIO: ("audio", "teal", "teal_dim"),
    core.KIND_NAME: ("copy", "pink", "pink_dim"),
    core.KIND_DIR: ("folder", "orange", "orange_dim"),
    core.KIND_ARCHIVE: ("layers", "cyan", "cyan_dim"),
}


def kind_style(kind: str):
    return KIND_STYLE.get(kind, ("document", "text_dim", "chip_bg"))


def meta_text(item) -> str:
    parts = [core.human_size(item.size)]
    if item.duration:
        parts.append(core.format_duration(item.duration))
    if item.dims:
        parts.append(item.dims)
    if len(parts) == 1:
        parts.append(core.format_date(item.mtime))
    return " · ".join(parts)


class TileArea(QWidget):
    """一组文件的瓦片网格；单击勾选、双击打开、右键菜单、点「保留」改保留项。"""

    def __init__(self, card: "GroupCard", parent=None):
        super().__init__(parent)
        self.card = card
        self.win = card.win
        self.results = card.results
        self.group = card.group
        self._thumbs: dict[int, QImage] = {}
        self._hover = -1
        self._click_timer = QTimer(self)
        self._click_timer.setSingleShot(True)
        self._click_timer.setInterval(200)
        self._click_timer.timeout.connect(self._fire_click)
        self._pending_index = -1
        self._keep_rects: dict[int, QRectF] = {}
        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self._request_all()

    # ------------------------------------------------------------ 尺寸
    def _cols(self) -> int:
        w = max(self.width(), TILE_W)
        return max(1, (w + GAP) // (TILE_W + GAP))

    def _rows(self) -> int:
        n = len(self.group.items)
        cols = self._cols()
        return max(1, (n + cols - 1) // cols)

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(TILE_W * self._cols(), self._rows() * (TILE_H + GAP) - GAP)

    def _relayout(self) -> None:
        self.setFixedHeight(max(1, self._rows() * (TILE_H + GAP) - GAP))

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        self._relayout()

    def _tile_rect(self, index: int) -> QRectF:
        cols = self._cols()
        row, col = divmod(index, cols)
        return QRectF(col * (TILE_W + GAP), row * (TILE_H + GAP), TILE_W, TILE_H)

    def _hit(self, pos: QPointF) -> int:
        for i in range(len(self.group.items)):
            if self._tile_rect(i).contains(pos):
                return i
        return -1

    # ------------------------------------------------------------ 缩略图
    def _request_all(self) -> None:
        for i, item in enumerate(self.group.items):
            try:
                self.win.thumbs.request(
                    item.path, item.mtime, THUMB_BOX,
                    lambda img, idx=i: self._thumb_ready(idx, img))
            except Exception:
                pass

    def _thumb_ready(self, index: int, image) -> None:
        try:
            from shiboken6 import isValid
            if not isValid(self):
                return
        except Exception:
            pass
        if image is None:
            return
        self._thumbs[index] = image
        self.update()

    # ------------------------------------------------------------ 绘制
    def paintEvent(self, event):  # noqa: N802
        p = theme.palette()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        self._keep_rects.clear()
        g = self.group
        for i, item in enumerate(g.items):
            rect = self._tile_rect(i)
            x, y = rect.x(), rect.y()
            key = str(item.path)
            selected = self.results.is_selected(key)
            keep = (i == g.keep)
            hover = (i == self._hover)

            # 瓦片底与描边
            bg = QColor(p["red_dim"] if selected else p["card_inset"])
            if selected:
                pen = QPen(QColor(p["red"]), 2)
            elif keep:
                pen = QPen(QColor(p["border_strong"]), 1)
            elif hover:
                pen = QPen(QColor(p["border_strong"]), 1)
            else:
                pen = QPen(QColor(p["border_soft"]), 1)
            painter.setPen(pen)
            painter.setBrush(bg)
            painter.drawRoundedRect(rect, 10, 10)

            # 缩略图区
            thumb = QRectF(x, y, TILE_W, THUMB_H)
            img = self._thumbs.get(i)
            if img is not None and not img.isNull():
                clip = QPainterPath()
                clip.addRoundedRect(thumb, 10, 10)
                painter.save()
                painter.setClipPath(clip)
                painter.drawImage(thumb, img)
                if selected:
                    dim = QColor(p["red"])
                    dim.setAlpha(72)
                    painter.fillRect(thumb, dim)
                    shade = QColor(10, 12, 18, 92)
                    painter.fillRect(thumb, shade)
                painter.restore()
            else:
                if core.is_video(item.path):
                    ic, col = "play", p["violet"]
                elif core.is_photo(item.path):
                    ic, col = "image", p["amber"]
                elif item.path.is_dir():
                    ic, col = "folder", p["orange"]
                else:
                    ic, col = "document", p["text_dim"]
                dpr = round(max(1.0, float(self.devicePixelRatioF() or 1.0)), 1)
                pix = icons.icon_pixmap(ic, col, 26, dpr)
                painter.drawPixmap(int(x + TILE_W / 2 - 13),
                                   int(y + THUMB_H / 2 - 13), pix)
                if not core.is_photo(item.path) and not core.is_video(item.path) \
                        and not item.path.is_dir():
                    ext = item.path.suffix.replace(".", "").upper() or "FILE"
                    font = QFont(self.font())
                    font.setPixelSize(10)
                    font.setWeight(QFont.Weight.Bold)
                    painter.setFont(font)
                    painter.setPen(QColor(p["muted"]))
                    painter.drawText(QRectF(x, y + THUMB_H / 2 + 12, TILE_W, 16),
                                     Qt.AlignmentFlag.AlignCenter, ext[:6])

            # 勾选圈
            cx, cy, r = x + 15, y + 15, 9.0
            painter.setPen(QPen(QColor(p["border_strong"] if not selected else p["red"]), 1))
            painter.setBrush(QColor(p["red"] if selected else p["card"]))
            painter.drawEllipse(QPointF(cx, cy), r, r)
            if selected:
                dpr = round(max(1.0, float(self.devicePixelRatioF() or 1.0)), 1)
                tick = icons.icon_pixmap("check", "#FFFFFF", 11, dpr)
                painter.drawPixmap(int(cx - 5.5), int(cy - 5.5), tick)

            # 保留徽标
            if keep:
                font = QFont(self.font())
                font.setPixelSize(11)
                font.setWeight(QFont.Weight.DemiBold)
                fm = QFontMetrics(font)
                bw = fm.horizontalAdvance("保留") + 16
                badge = QRectF(x + TILE_W - 8 - bw, y + 8, bw, 20)
                painter.setPen(QPen(QColor(p["keep_border"]), 1))
                painter.setBrush(QColor(p["keep_bg"]))
                painter.drawRoundedRect(badge, 7, 7)
                painter.setFont(font)
                painter.setPen(QColor(p["green"]))
                painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, "保留")
                self._keep_rects[i] = badge

            # 文字：文件名 / 所在目录 / 大小等
            name_font = QFont(self.font())
            name_font.setPixelSize(12)
            name_font.setWeight(QFont.Weight.DemiBold)
            small_font = QFont(self.font())
            small_font.setPixelSize(11)
            fm_name = QFontMetrics(name_font)
            fm_small = QFontMetrics(small_font)
            painter.setFont(name_font)
            painter.setPen(QColor(p["text"]))
            painter.drawText(
                QRectF(x, y + THUMB_H + 7, TILE_W - 2, 18),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                fm_name.elidedText(item.name, Qt.TextElideMode.ElideMiddle,
                                   TILE_W - 4))
            painter.setFont(small_font)
            painter.setPen(QColor(p["muted"]))
            painter.drawText(
                QRectF(x, y + THUMB_H + 25, TILE_W - 2, 15),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                fm_small.elidedText(str(item.path.parent),
                                    Qt.TextElideMode.ElideMiddle, TILE_W - 4))
            painter.drawText(
                QRectF(x, y + THUMB_H + 41, TILE_W - 2, 15),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                fm_small.elidedText(meta_text(item),
                                    Qt.TextElideMode.ElideMiddle, TILE_W - 4))
        painter.end()

    # ------------------------------------------------------------ 鼠标
    def mousePressEvent(self, event):  # noqa: N802
        idx = self._hit(event.position())
        if idx < 0:
            super().mousePressEvent(event)
            return
        if event.button() == Qt.MouseButton.RightButton:
            self._click_timer.stop()
            self._pending_index = -1
            self.results.show_tile_menu(self.card, idx,
                                        event.globalPosition().toPoint())
            return
        if event.button() == Qt.MouseButton.LeftButton:
            badge = self._keep_rects.get(idx)
            if badge is not None and badge.contains(event.position()):
                self._click_timer.stop()
                self._pending_index = -1
                self.results.set_keep(self.card, idx)
                return
            self._pending_index = idx
            self._click_timer.start()
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):  # noqa: N802
        idx = self._hit(event.position())
        if idx >= 0 and event.button() == Qt.MouseButton.LeftButton:
            self._click_timer.stop()
            self._pending_index = -1
            self.win.open_file(self.group.items[idx].path)
            return
        super().mouseDoubleClickEvent(event)

    def _fire_click(self) -> None:
        idx, self._pending_index = self._pending_index, -1
        if idx >= 0:
            self.results.toggle_item(self.card, idx)

    def mouseMoveEvent(self, event):  # noqa: N802
        idx = self._hit(event.position())
        if idx != self._hover:
            self._hover = idx
            if idx >= 0:
                self.setCursor(Qt.CursorShape.PointingHandCursor)
                badge = self._keep_rects.get(idx)
                tip = (str(self.group.items[idx].path) if badge is None
                       or not badge.contains(event.position())
                       else "点击设为保留项")
                QToolTip.showText(event.globalPosition().toPoint(), tip, self)
            else:
                self.unsetCursor()
                QToolTip.hideText()
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event):  # noqa: N802
        if self._hover != -1:
            self._hover = -1
            self.update()
        QToolTip.hideText()
        super().leaveEvent(event)


class GroupCard(QFrame):
    """一张分组卡片；`refresh()` 只重画瓦片（勾选/保留变了时调）。"""

    def __init__(self, parent, win, results, group):
        super().__init__(parent)
        self.win = win
        self.results = results
        self.group = group
        self.setObjectName("card")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 14, 16, 14)
        outer.setSpacing(8)

        head = QHBoxLayout()
        head.setSpacing(10)
        icon, color, dim = kind_style(group.kind)
        head.addWidget(Chip(group.kind, icon=icon, color=color, bg=dim,
                            height=26, font_size=12))
        head.addWidget(make_label(f"{len(group.items)} 个版本", "muted"))
        if group.items and len(group.items) >= 2:
            keep_idx = min(max(0, group.keep), len(group.items) - 1)
            reclaim = sum(it.size for i, it in enumerate(group.items) if i != keep_idx)
            if reclaim > 0:
                head.addWidget(Chip(f"可省 {core.human_size(reclaim)}",
                                    color="green", bg="green_dim",
                                    height=22, font_size=11))
        if group.similarity < 100 and group.kind not in (core.KIND_EXACT,):
            sim_val = max(0, min(100, int(group.similarity)))
            bar = QFrame()
            bar.setFixedSize(48, 6)
            bar.setStyleSheet(
                f"background: {theme.palette()['track_off']}; border-radius: 3px;")
            fill = QFrame(bar)
            fill.setGeometry(0, 0, max(4, int(48 * sim_val / 100)), 6)
            fill_color = theme.palette()["green" if sim_val >= 95 else ("amber" if sim_val >= 85 else "accent")]
            fill.setStyleSheet(f"background: {fill_color}; border-radius: 3px;")
            head.addWidget(bar, 0, Qt.AlignmentFlag.AlignVCenter)
            head.addWidget(make_label(f"{sim_val}%", "muted"))
        head.addStretch(1)
        head.addWidget(link_button("重置", lambda: results.reset_group(self),
                                   icon="refresh"))
        if len(group.items) >= 2:
            head.addWidget(link_button("对比",
                                       lambda: results.open_compare(self),
                                       icon="compare"))
        head.addWidget(link_button("打开位置", self._open_folder,
                                   icon="folder-open"))
        outer.addLayout(head)

        if group.note:
            outer.addWidget(make_label(group.note, "muted", wrap=True))

        self.tiles = TileArea(self)
        outer.addWidget(self.tiles)
        self.tiles._relayout()

    def refresh(self) -> None:
        self.tiles.update()

    def _open_folder(self) -> None:
        if self.group.items:
            self.win.reveal_file(self.group.items[0].path)
