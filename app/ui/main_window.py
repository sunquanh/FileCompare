"""主窗口：侧栏导航 + 页面栈 + 全局状态/主题/快捷键/后台服务。"""
from __future__ import annotations

import sys
import threading
from pathlib import Path

from PySide6.QtCore import QByteArray, QSize, Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QFrame, QHBoxLayout, QLabel,
                               QMainWindow, QPushButton, QStackedWidget,
                               QVBoxLayout, QWidget)

from ..core import runtime
from ..core.constants import APP_CN, APP_NAME, VERSION
from ..core.settings import Settings
from ..core.thumbnails import ThumbnailService
from ..core.worker import TaskRunner
from . import dialogs, icons, theme
from .pages.logs import LogPage
from .pages.organize import OrganizePage
from .pages.rename import RenamePage
from .pages.results import ResultsPage
from .pages.scan import ScanPage
from .pages.watermark import WatermarkPage
from .widgets import ToggleSwitch, make_label, show_toast

NAV_ITEMS = [
    ("scan", "扫描文件夹", "search", "workspace"),
    ("results", "扫描结果", "layers", "workspace"),
    ("logs", "运行日志", "list", "workspace"),
    ("organize", "文件整理", "clock", "tools"),
    ("rename", "批量重命名", "edit", "tools"),
    ("watermark", "照片去水印", "image", "tools"),
]

_HELP_TEXT = (
    "1. 选择要检查的文件夹，勾选需要检测的重复类型。\n"
    "   完全重复 / 相似照片 / 重复视频 / 同名相似，可同时检测。\n"
    "2. 扫描只读取文件，不会修改或删除任何内容。\n"
    "   重复扫描同一批文件时会复用指纹缓存，速度更快。\n"
    "3. 结果按「组」展示，同组是内容相同或高度相似的文件。\n"
    "   每组默认保留清晰度/体积最合适的一个，其余会被勾选。\n"
    "4. 点击缩略图可切换是否清理；双击可直接打开文件；\n"
    "   右键可「设为保留项」或在资源管理器中定位。\n"
    "5. 确认后移入回收站，随时可以还原。\n\n"
    "工具箱\n"
    "· 文件整理：按类型或日期把文件归到子文件夹，\n"
    "  支持预览、复制/移动、清理空目录，并可一键撤销。\n"
    "· 批量重命名：查找替换、前后缀、序号模板、大小写，\n"
    "  先实时预览再执行，也可一键撤销。\n"
    "· 照片去水印：选一张照片点「一键去水印」，结果另存不覆盖原图；\n"
    "  可在预览上拖框只处理局部，解不净会自动把残留框好。\n\n"
    "提示：照片相似度检测最实用；视频检测需要解码关键帧，较慢。"
)


class _StatusDot(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._color = "green"
        self.setFixedSize(8, 8)

    def set_color(self, color: str) -> None:
        self._color = color
        self.update()

    def paintEvent(self, event):  # noqa: N802
        from PySide6.QtGui import QColor, QPainter
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(theme.palette().get(self._color,
                                                    theme.palette()["green"])))
        painter.drawEllipse(self.rect())
        painter.end()


class MainWindow(QMainWindow):
    update_ready = Signal(str)

    def __init__(self, initial_dir: str | None = None, start_page: str = "scan"):
        super().__init__()
        self.settings = Settings()
        theme.set_palette(self.settings.get("theme", "dark"))
        self.setWindowTitle(f"{APP_NAME} · {APP_CN}")
        self.setMinimumSize(1020, 680)
        self.setWindowIcon(icons.icon_qicon("layers", theme.palette()["accent"], 24))

        self.scanning = False
        self.result = None
        self._closed = False
        self._result_count = 0
        self._theme_name = theme.current_name()

        self.runner = TaskRunner(self, self.log)
        self.thumbs = ThumbnailService(self, workers=4)
        self.update_ready.connect(self._on_update_available)

        self._build_shell()
        self._build_pages()
        self._apply_stylesheet()
        self._restore_geometry()

        self.show_page(start_page)
        self.scan_page.set_path(initial_dir or self.settings.get("last_dir", ""))

        self.log("界面已启动，引擎就绪", "ok")
        self.log(f"依赖：numpy {self._dep('numpy')} · Pillow {self._dep('PIL')} · "
                 f"OpenCV {self._dep('cv2')}", "info")

        self._install_shortcuts()
        if self.settings.get("check_update", True):
            threading.Thread(target=self._check_update_bg, daemon=True,
                             name="update-check").start()

    @staticmethod
    def _dep(name: str) -> str:
        try:
            mod = __import__(name)
            return getattr(mod, "__version__", "ok")
        except Exception:
            return "缺失"

    # ------------------------------------------------------------ 外壳
    def _build_shell(self) -> None:
        root = QWidget()
        root.setObjectName("root")
        self.central = root
        self.setCentralWidget(root)
        lay = QHBoxLayout(root)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        # ---- 侧栏
        side = QFrame()
        side.setObjectName("sidebar")
        side.setFixedWidth(232)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(0)
        self.sidebar = side
        lay.addWidget(side)

        brand = QWidget()
        bl = QHBoxLayout(brand)
        bl.setContentsMargins(20, 22, 20, 16)
        bl.setSpacing(11)
        logo = QLabel()
        logo.setPixmap(icons.logo_pixmap(38))
        logo.setFixedSize(38, 38)
        bl.addWidget(logo)
        col = QVBoxLayout()
        col.setSpacing(1)
        name = make_label(APP_NAME, "brandName")
        name.setObjectName("brandName")
        col.addWidget(name)
        sub = QLabel(APP_CN)
        sub.setObjectName("brandSub")
        col.addWidget(sub)
        bl.addLayout(col, 1)
        sl.addWidget(brand)

        div_wrap = QHBoxLayout()
        div_wrap.setContentsMargins(18, 0, 18, 0)
        div = QFrame()
        div.setObjectName("brandDivider")
        div.setFixedHeight(1)
        div_wrap.addWidget(div)
        sl.addLayout(div_wrap)

        self.nav: dict[str, QPushButton] = {}
        self._nav_icons: dict[str, str] = {}
        self._nav_labels: dict[str, str] = {}

        def group(text: str) -> None:
            lab = QLabel(text)
            lab.setObjectName("navGroup")
            sl.addWidget(lab)

        group("工 作 区")
        for key, label, icon, grp in NAV_ITEMS:
            if grp == "tools" and "organize" not in self.nav:
                group("工 具 箱")
            self._add_nav(sl, key, label, icon)

        # 最近扫描（有记录时才显示）
        self.recent_wrap = QWidget()
        self.recent_layout = QVBoxLayout(self.recent_wrap)
        self.recent_layout.setContentsMargins(0, 0, 0, 0)
        self.recent_layout.setSpacing(0)
        sl.addWidget(self.recent_wrap)
        self._rebuild_recent()

        sl.addStretch(1)

        # 状态卡
        st_wrap = QHBoxLayout()
        st_wrap.setContentsMargins(14, 0, 14, 10)
        card = QFrame()
        card.setObjectName("statusCard")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(14, 10, 14, 10)
        cl.setSpacing(5)
        row = QHBoxLayout()
        row.setSpacing(8)
        self._dot = _StatusDot()
        row.addWidget(self._dot)
        self._status_text = make_label("引擎就绪", "h3")
        row.addWidget(self._status_text, 1)
        cl.addLayout(row)
        self._status_sub = make_label("本地离线处理 · 不上传文件", "muted")
        cl.addWidget(self._status_sub)
        st_wrap.addWidget(card)
        sl.addLayout(st_wrap)

        # 使用说明 / 主题 / 检查更新 / 版本
        self.help_btn = self._plain_nav("使用说明", "info", self._show_help)
        sl.addWidget(self.help_btn)
        self.theme_btn = self._plain_nav("白天主题", "sun", self.toggle_theme)
        sl.addWidget(self.theme_btn)

        upd_wrap = QHBoxLayout()
        upd_wrap.setContentsMargins(24, 8, 20, 8)
        upd_wrap.setSpacing(6)
        upd_wrap.addWidget(make_label("启动时检查新版本", "muted"))
        upd_wrap.addStretch(1)
        self.sw_check_update = ToggleSwitch(
            checked=bool(self.settings.get("check_update", True)),
            command=self._on_check_update_toggle)
        upd_wrap.addWidget(self.sw_check_update)
        sl.addLayout(upd_wrap)

        ver_wrap = QHBoxLayout()
        ver_wrap.setContentsMargins(24, 0, 24, 14)
        ver = make_label(f"v{VERSION} · 本地离线", "faint")
        ver_wrap.addWidget(ver)
        ver_wrap.addStretch(1)
        sl.addLayout(ver_wrap)

        # ---- 主区域
        self.stack = QStackedWidget()
        lay.addWidget(self.stack, 1)

    def _add_nav(self, layout, key: str, label: str, icon: str) -> None:
        btn = QPushButton(label)
        btn.setObjectName("navItem")
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setFixedHeight(38)
        btn.setIconSize(QSize(17, 17))
        btn.clicked.connect(lambda _=False, k=key: self.show_page(k))
        layout.addWidget(btn)
        self.nav[key] = btn
        self._nav_icons[key] = icon
        self._nav_labels[key] = label

    def _plain_nav(self, label: str, icon: str, command) -> QPushButton:
        btn = QPushButton(label)
        btn.setObjectName("navItem")
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setFixedHeight(34)
        btn.setIconSize(QSize(16, 16))
        btn.clicked.connect(lambda _=False: command())
        btn._icon_name = icon  # type: ignore[attr-defined]
        btn._icon_color = "muted"  # type: ignore[attr-defined]
        return btn

    def _build_pages(self) -> None:
        self.scan_page = ScanPage(self, self.stack)
        self.results_page = ResultsPage(self, self.stack)
        self.log_page = LogPage(self, self.stack)
        self.organize_page = OrganizePage(self, self.stack)
        self.rename_page = RenamePage(self, self.stack)
        self.watermark_page = WatermarkPage(self, self.stack)
        self.pages = {
            "scan": self.scan_page, "results": self.results_page,
            "logs": self.log_page, "organize": self.organize_page,
            "rename": self.rename_page, "watermark": self.watermark_page,
        }
        self.results = self.results_page
        for page in self.pages.values():
            self.stack.addWidget(page)

    # ------------------------------------------------------------ 主题
    def _apply_stylesheet(self) -> None:
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(theme.build_qss())

    def _refresh_widgets(self) -> None:
        self._apply_stylesheet()
        for w in self.findChildren(QWidget):
            try:
                if hasattr(w, "refresh_theme"):
                    w.refresh_theme()
                elif hasattr(w, "refresh"):
                    w.refresh()
                w.update()
            except Exception:
                pass
        self._sync_nav_icons()
        self._sync_theme_button()
        self._dot.update()

    def _sync_nav_icons(self) -> None:
        p = theme.palette()
        current = self.stack.currentWidget() if hasattr(self, "stack") else None
        for key, btn in self.nav.items():
            page = self.pages.get(key)
            active = page is current
            color = p["accent"] if active else p["text_dim"]
            btn.setIcon(icons.icon_qicon(self._nav_icons[key], color, 17))
        for btn in (self.help_btn, self.theme_btn):
            color = p["text_dim"]
            btn.setIcon(icons.icon_qicon(btn._icon_name, color, 16))

    def _sync_theme_button(self) -> None:
        if self._theme_name == "dark":
            text, icon = "白天主题", "sun"
        else:
            text, icon = "深色主题", "moon"
        self.theme_btn.setText(text)
        self.theme_btn._icon_name = icon
        p = theme.palette()
        self.theme_btn.setIcon(icons.icon_qicon(icon, p["text_dim"], 16))

    def toggle_theme(self) -> None:
        self.set_theme("light" if self._theme_name == "dark" else "dark")

    def set_theme(self, name: str) -> None:
        name = theme.normalize_name(name)
        if name == self._theme_name:
            return
        self._theme_name = name
        theme.set_palette(name)
        self._refresh_widgets()
        self.settings["theme"] = name
        self.settings.save()
        self.log(f"已切换到{'白天' if name == 'light' else '深色'}主题", "info")

    # ------------------------------------------------------------ 导航
    def show_page(self, name: str) -> None:
        if name not in self.pages:
            return
        page = self.pages[name]
        self.stack.setCurrentWidget(page)
        for key, btn in self.nav.items():
            btn.setProperty("active", key == name)
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        self._sync_nav_icons()
        try:
            page.on_show()
        except Exception as exc:
            self.log(f"页面刷新失败：{exc}", "warn")

    def set_result_count(self, n: int) -> None:
        self._result_count = int(n or 0)
        label = self._nav_labels["results"]
        if self._result_count:
            self.nav["results"].setText(f"{label}  {self._result_count}")
        else:
            self.nav["results"].setText(label)

    # ------------------------------------------------------------ 最近扫描
    def record_recent(self, path: str) -> None:
        recent = [path]
        for p in self.settings.get("recent_dirs", []):
            if p != path and len(recent) < 5:
                recent.append(p)
        self.settings["recent_dirs"] = recent
        self.settings.save()
        self._rebuild_recent()

    def _rebuild_recent(self) -> None:
        while self.recent_layout.count():
            item = self.recent_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        # 只过滤显示，不写回设置：U 盘拔掉/网盘断开时条目暂时不显示，盘回来还在
        recent = [p for p in self.settings.get("recent_dirs", [])
                  if p and Path(p).exists()][:5]
        if not recent:
            self.recent_wrap.setVisible(False)
            return
        self.recent_wrap.setVisible(True)
        header = QLabel("最 近 扫 描")
        header.setObjectName("navGroup")
        self.recent_layout.addWidget(header)
        for path in recent:
            name = Path(path).name or path
            btn = QPushButton(name)
            btn.setObjectName("recentItem")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setFixedHeight(32)
            btn.setIconSize(QSize(15, 15))
            btn.setIcon(icons.icon_qicon("folder", theme.palette()["muted"], 15))
            btn.setToolTip(path)
            btn.clicked.connect(lambda _=False, p=path: self._open_recent(p))
            self.recent_layout.addWidget(btn)

    def _open_recent(self, path: str) -> None:
        self.scan_page.set_path(path)
        self.show_page("scan")

    # ------------------------------------------------------------ 状态 / 日志 / 提示
    def set_status(self, text: str, color: str = "green",
                   sub: str = "本地离线处理 · 不上传文件") -> None:
        self._status_text.setText(text)
        self._status_sub.setText(sub)
        self._dot.set_color(color)

    def log(self, message: str, level: str = "info") -> None:
        page = getattr(self, "log_page", None)
        if page is not None:
            page.add(message, level)

    def toast(self, text: str, kind: str = "info", duration: int = 2600) -> None:
        try:
            show_toast(self.central, text, kind, duration, bottom_margin=84,
                       right_margin=28)
        except Exception:
            pass

    def open_file(self, path) -> None:
        runtime.open_path(path)

    def reveal_file(self, path) -> None:
        runtime.reveal(path)

    def copy_text(self, text) -> None:
        app = QApplication.instance()
        if app is not None:
            app.clipboard().setText(str(text))
        self.toast("路径已复制", "ok")

    def _show_help(self) -> None:
        dialogs.alert(self, "使用说明", _HELP_TEXT, icon="info")

    def _on_check_update_toggle(self, value) -> None:
        self.settings["check_update"] = bool(value)
        self.settings.save()

    def _check_update_bg(self) -> None:
        tag = runtime.check_for_update()
        if tag:
            try:
                self.update_ready.emit(tag)
            except RuntimeError:
                pass

    def _on_update_available(self, tag: str) -> None:
        msg = f"发现新版本 {tag}，可到 GitHub Releases 下载"
        self.log(msg, "info")
        self.toast(msg, "info", 6000)

    # ------------------------------------------------------------ 快捷键
    def _install_shortcuts(self) -> None:
        def sc(seq: str, slot) -> None:
            shortcut = QShortcut(QKeySequence(seq), self)
            shortcut.activated.connect(slot)

        sc("Ctrl+O", lambda: self.show_page("scan"))
        for i, key in enumerate(("scan", "results", "logs", "organize",
                                 "rename", "watermark"), 1):
            sc(f"Ctrl+{i}", lambda k=key: self.show_page(k))
        sc("Delete", self._shortcut_delete)
        sc("Ctrl+A", self._shortcut_select_all)
        sc("Ctrl+F", self._shortcut_focus_search)

    @staticmethod
    def _text_focus() -> bool:
        from PySide6.QtWidgets import QLineEdit, QPlainTextEdit, QTextEdit
        w = QApplication.focusWidget()
        return isinstance(w, (QLineEdit, QPlainTextEdit, QTextEdit))

    def _shortcut_delete(self) -> None:
        if self._text_focus():
            return
        if self.stack.currentWidget() is not self.results_page:
            return
        try:
            if self.results_page.selection:
                self.results_page.ask_delete()
        except Exception:
            pass

    def _shortcut_select_all(self) -> None:
        if self._text_focus():
            return
        if self.stack.currentWidget() is not self.results_page:
            return
        try:
            self.results_page.pick_all_but_keep()
        except Exception:
            pass

    def _shortcut_focus_search(self) -> None:
        self.show_page("results")
        try:
            self.results_page.search.setFocus()
            self.results_page.search.selectAll()
        except Exception:
            pass

    # ------------------------------------------------------------ 几何 / 关闭
    def _restore_geometry(self) -> None:
        raw = self.settings.get("geometry") or ""
        restored = False
        if isinstance(raw, str) and raw:
            try:
                data = QByteArray.fromBase64(raw.encode("ascii"))
                if not data.isEmpty():
                    restored = self.restoreGeometry(data)
            except Exception:
                restored = False
        if not restored:
            screen = QApplication.primaryScreen()
            if screen is not None:
                avail = screen.availableGeometry()
                w = min(1240, avail.width() - 40)
                h = min(820, avail.height() - 80)
                self.resize(w, h)
                self.move(avail.x() + max(20, (avail.width() - w) // 2),
                          avail.y() + max(20, (avail.height() - h) // 2 - 16))
            else:
                self.resize(1240, 820)

    def closeEvent(self, event):  # noqa: N802
        if self.scanning:
            if dialogs.confirm(
                    self, "扫描还在进行", "现在退出会中断当前扫描。确定要退出吗？",
                    ok_text="退出", cancel_text="继续扫描",
                    icon="warning") != "ok":
                event.ignore()
                return
            handle = getattr(self.results_page, "_scan_handle", None)
            if handle is not None:
                handle.cancel.set()
        busy_tool = (getattr(self.organize_page, "busy", False)
                     or getattr(self.rename_page, "busy", False))
        if busy_tool:
            if dialogs.confirm(
                    self, "文件操作还在进行",
                    "现在退出可能中断当前整理或重命名。\n"
                    "已经处理的文件会保留操作记录，下次可以撤销。\n\n"
                    "确定要退出吗？",
                    ok_text="退出", cancel_text="继续等待",
                    icon="warning") != "ok":
                event.ignore()
                return
        try:
            self.settings["geometry"] = bytes(
                self.saveGeometry().toBase64()).decode("ascii")
            self.settings.save()
        except Exception:
            pass
        self._closed = True
        try:
            self.thumbs.stop()
        except Exception:
            pass
        try:
            self.runner.shutdown(1200)
        except Exception:
            pass
        event.accept()
