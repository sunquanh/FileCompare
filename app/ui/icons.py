"""SVG 图标库：统一 24×24 线性图标，按 (名称, 颜色, 尺寸) 缓存渲染结果。"""
from __future__ import annotations

from functools import lru_cache

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import (QColor, QIcon, QLinearGradient, QPainter, QPainterPath,
                           QPen, QPixmap)
from PySide6.QtSvg import QSvgRenderer

_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" '
    'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="{sw}" '
    'stroke-linecap="round" stroke-linejoin="round">{body}</svg>'
)

ICONS: dict[str, str] = {
    "search": '<circle cx="11" cy="11" r="7"/><path d="m20 20-3.6-3.6"/>',
    "layers": '<path d="m12 3 9 5-9 5-9-5 9-5Z"/><path d="m3 12 9 5 9-5"/>'
              '<path d="m3 16 9 5 9-5"/>',
    "list": '<path d="M9 6h12M9 12h12M9 18h12"/>'
            '<path d="M4 6h.01M4 12h.01M4 18h.01"/>',
    "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3.2 2"/>',
    "history": '<path d="M3 12a9 9 0 1 0 2.8-6.5L3 8"/><path d="M3 3v5h5"/>'
               '<path d="M12 7v5l3 2"/>',
    "edit": '<path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z"/>',
    "image": '<rect x="3" y="4" width="18" height="16" rx="2.5"/>'
             '<circle cx="8.5" cy="9.5" r="1.5"/><path d="m21 15-4.5-4.5L6 20"/>',
    "folder": '<path d="M3 7.5A2.5 2.5 0 0 1 5.5 5H9l2 2.2h7.5A2.5 2.5 0 0 1 21 9.7v7.8'
              'A2.5 2.5 0 0 1 18.5 20h-13A2.5 2.5 0 0 1 3 17.5Z"/>',
    "document": '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8Z"/>'
                '<path d="M14 3v5h5"/><path d="M9 13h6M9 17h5"/>',
    "video": '<rect x="3" y="5.5" width="12.5" height="13" rx="2.5"/>'
             '<path d="m15.5 10.5 5-3v9l-5-3"/>',
    "audio": '<path d="M9 18V6l10-2.2V16"/><circle cx="6.5" cy="18" r="2.5"/>'
             '<circle cx="16.5" cy="15.8" r="2.5"/>',
    "copy": '<rect x="9" y="9" width="11" height="11" rx="2.2"/>'
            '<path d="M5.5 15H5a2 2 0 0 1-2-2V4.5a2 2 0 0 1 2-2h8.5a2 2 0 0 1 2 2V5"/>',
    "filter": '<path d="M3.5 5h17l-6.5 7.6v5.4l-4 2v-7.4Z"/>',
    "shield": '<path d="M12 3 4.5 6v6c0 4.7 3.2 7.8 7.5 9 4.3-1.2 7.5-4.3 7.5-9V6Z"/>'
              '<path d="m9 12 2 2 4-4"/>',
    "check": '<path d="m5 12.5 4.5 4.5L19 7"/>',
    "check-circle": '<circle cx="12" cy="12" r="9"/><path d="m8 12.5 2.7 2.7L16 9.5"/>',
    "trash": '<path d="M4 7h16M9.5 7V4.5h5V7M6.5 7l.9 12.5a1.5 1.5 0 0 0 1.5 1.4h6.2'
             'a1.5 1.5 0 0 0 1.5-1.4L17.5 7"/><path d="M10 11v6M14 11v6"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5.5M12 7.8h.01"/>',
    "warning": '<path d="M12 3.5 2.5 19.5h19Z"/><path d="M12 10v4.2M12 17h.01"/>',
    "save": '<path d="M5 3.5h11l3 3V19a1.5 1.5 0 0 1-1.5 1.5h-12A1.5 1.5 0 0 1 4 19V5'
            'A1.5 1.5 0 0 1 5.5 3.5Z"/><path d="M8 3.5v5.5h7V3.5M8 20.5v-7h8v7"/>',
    "refresh": '<path d="M20.5 12a8.5 8.5 0 1 1-2.6-6.1L20.5 8"/><path d="M20.5 3.5V8H16"/>',
    "link": '<path d="M10 13a5 5 0 0 0 7.1 0l2.5-2.5a5 5 0 0 0-7.1-7.1L11.2 4.7"/>'
            '<path d="M14 11a5 5 0 0 0-7.1 0l-2.5 2.5a5 5 0 0 0 7.1 7.1l1.3-1.3"/>',
    "eye": '<path d="M2.5 12S6 5.5 12 5.5 21.5 12 21.5 12 18 18.5 12 18.5 2.5 12 2.5 12Z"/>'
           '<circle cx="12" cy="12" r="3"/>',
    "stop": '<rect x="6" y="6" width="12" height="12" rx="2.5"/>',
    "sun": '<circle cx="12" cy="12" r="4"/><path d="M12 2.5v2M12 19.5v2M4.6 4.6l1.4 1.4'
           'M18 18l1.4 1.4M2.5 12h2M19.5 12h2M4.6 19.4 6 18M18 6l1.4-1.4"/>',
    "moon": '<path d="M20.5 13.2A8.6 8.6 0 1 1 10.8 3.5a6.8 6.8 0 0 0 9.7 9.7Z"/>',
    "settings": '<path d="M4 7h8M16 7h4M4 12h3M11 12h9M4 17h11M19 17h1"/>'
                '<circle cx="14" cy="7" r="2"/><circle cx="9" cy="12" r="2"/>'
                '<circle cx="17" cy="17" r="2"/>',
    "open": '<path d="M14 4h6v6M20 4l-9 9"/><path d="M18.5 14v5a1.5 1.5 0 0 1-1.5 1.5H5'
            'A1.5 1.5 0 0 1 3.5 19V7A1.5 1.5 0 0 1 5 5.5h5"/>',
    "compare": '<rect x="3" y="4.5" width="7.2" height="15" rx="1.8"/>'
               '<rect x="13.8" y="4.5" width="7.2" height="15" rx="1.8"/>',
    "x": '<path d="M6 6l12 12M18 6 6 18"/>',
    "chevron-left": '<path d="m15 5.5-6.5 6.5 6.5 6.5"/>',
    "chevron-right": '<path d="m9 5.5 6.5 6.5L9 18.5"/>',
    "chevron-down": '<path d="m5.5 9 6.5 6.5L18.5 9"/>',
    "chevron-up": '<path d="m5.5 15 6.5-6.5L18.5 15"/>',
    "sparkles": '<path d="M11 3.5l1.8 4.2 4.2 1.8-4.2 1.8L11 15.5 9.2 11.3 5 9.5l4.2-1.8Z"/>'
                '<path d="M18.5 14.5l.9 2.1 2.1.9-2.1.9-.9 2.1-.9-2.1-2.1-.9 2.1-.9Z"/>',
    "plus": '<path d="M12 5v14M5 12h14"/>',
    "play": '<path d="M7.5 4.5v15l12-7.5Z"/>',
    "hard-drive": '<rect x="3" y="5" width="18" height="14" rx="2.5"/>'
                  '<path d="M3 13.5h18"/><path d="M7 16.5h.01M10.5 16.5h.01"/>',
    "arrow-right": '<path d="M4 12h16M14 6l6 6-6 6"/>',
    "undo": '<path d="M9 14 4 9l5-5"/><path d="M4 9h11a5 5 0 0 1 0 10h-3"/>',
    "crop": '<path d="M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3'
            'M8 20H5a1 1 0 0 1-1-1v-3"/>',
    "folder-open": '<path d="M3 7.5A2.5 2.5 0 0 1 5.5 5H9l2 2.2h7.5A2.5 2.5 0 0 1 21 9.7v1.3"/>'
                   '<path d="M3 10h18l-2.2 8.2a1.5 1.5 0 0 1-1.5 1.1H5.4a1.5 1.5 0 0 1-1.4-1.1Z"/>',
    "bolt": '<path d="M13 2.5 4.5 14H11l-1 7.5L19.5 10H13Z"/>',
    "tag": '<path d="M3.5 12.2V4.5a1 1 0 0 1 1-1h7.7l8.3 8.3a1.5 1.5 0 0 1 0 2.1l-6.6 6.6'
           'a1.5 1.5 0 0 1-2.1 0Z"/><circle cx="8" cy="8" r="1.3"/>',
    "home": '<path d="m3 11 9-8 9 8"/><path d="M5.5 9.8V20h13V9.8"/>',
    "eraser": '<path d="m7 20-3.2-3.2a1.5 1.5 0 0 1 0-2.1l8.6-8.6a1.5 1.5 0 0 1 2.1 0'
              'l5.4 5.4a1.5 1.5 0 0 1 0 2.1L14 20Z"/><path d="M9 20h11M9.5 9.5l6 6"/>',
    "sort": '<path d="M7 4v16M3.5 7.5 7 4l3.5 3.5M17 20V4M13.5 16.5 17 20l3.5-3.5"/>',
    "more": '<circle cx="5" cy="12" r="1.3"/><circle cx="12" cy="12" r="1.3"/>'
            '<circle cx="19" cy="12" r="1.3"/>',
    "fit": '<path d="M4 9V5.5A1.5 1.5 0 0 1 5.5 4H9M15 4h3.5A1.5 1.5 0 0 1 20 5.5V9'
           'M20 15v3.5a1.5 1.5 0 0 1-1.5 1.5H15M9 20H5.5A1.5 1.5 0 0 1 4 18.5V15"/>',
    "upload": '<path d="M12 16V4M7 8.5 12 4l5 4.5"/>'
              '<path d="M4 15v3.5A1.5 1.5 0 0 0 5.5 20h13a1.5 1.5 0 0 0 1.5-1.5V15"/>',
    "arrow-left-right": '<path d="M4 12h16M8 8l-4 4 4 4M16 8l4 4-4 4"/>',
}


@lru_cache(maxsize=512)
def icon_pixmap(name: str, color: str, size: int = 18, dpr: float = 2.0) -> QPixmap:
    """按颜色与尺寸渲染 SVG 图标，返回带 devicePixelRatio 的位图。"""
    body = ICONS.get(name, ICONS["info"])
    stroke_w = 1.9 if size >= 16 else 2.1
    svg = _SVG.format(color=color, sw=stroke_w, body=body)
    renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    px = max(1, int(round(size * dpr)))
    pix = QPixmap(px, px)
    pix.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    renderer.render(painter, QRectF(0, 0, px, px))
    painter.end()
    pix.setDevicePixelRatio(dpr)
    return pix


def icon_qicon(name: str, color: str, size: int = 18) -> QIcon:
    return QIcon(icon_pixmap(name, color, size))


@lru_cache(maxsize=8)
def logo_pixmap(size: int = 40) -> QPixmap:
    """应用图标：圆角渐变方块 + 两个叠放的白色圆角矩形。"""
    dpr = 2.0
    px = int(size * dpr)
    pix = QPixmap(px, px)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    grad = QLinearGradient(0, 0, px, px)
    grad.setColorAt(0.0, QColor("#5B78FF"))
    grad.setColorAt(1.0, QColor("#3A52E8"))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(grad)
    r = px * 0.26
    p.drawRoundedRect(QRectF(0, 0, px, px), r, r)
    # 叠放的两张「纸」
    pen = QPen(QColor(255, 255, 255, 235))
    pen.setWidthF(px * 0.075)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    back = QPainterPath()
    bx, by, bw, bh = px * 0.33, px * 0.24, px * 0.36, px * 0.40
    back.addRoundedRect(QRectF(bx, by, bw, bh), px * 0.06, px * 0.06)
    p.drawPath(back)
    front = QPainterPath()
    fx, fy, fw, fh = px * 0.40, px * 0.34, px * 0.34, px * 0.42
    front.addRoundedRect(QRectF(fx, fy, fw, fh), px * 0.06, px * 0.06)
    p.setBrush(QColor(255, 255, 255, 235))
    p.drawPath(front)
    p.end()
    pix.setDevicePixelRatio(dpr)
    return pix


def clear_cache() -> None:
    """释放缓存里的 QPixmap。退出前调用：QPixmap 必须在 QGuiApplication 存活时销毁。"""
    icon_pixmap.cache_clear()
    logo_pixmap.cache_clear()
