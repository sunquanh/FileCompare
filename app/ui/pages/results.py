"""扫描结果页：扫描进度、结果分组浏览、勾选、移入回收站/硬链接、还原与导出。"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import dedup_core as core
import dedup_tools as tools
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtWidgets import (QFileDialog, QFrame, QHBoxLayout, QMenu,
                               QStackedWidget, QVBoxLayout, QWidget)

from ...core.runtime import short_root
from ...services import scan as scan_svc
from .. import dialogs, theme
from ..widgets import (Button, Chip, EmptyState, IconLabel, ProgressRing,
                       SearchBox, Segmented, make_label)
from .base import Page, ScrollBody
from .compare import CompareDialog
from .group_card import GroupCard

_EMPTY_MARGINS = (32, 24, 32, 0)


class ResultsPage(Page):
    def __init__(self, win, parent=None):
        super().__init__(win, parent)
        self.result = None
        self.options = None
        self.scanning = False
        self.busy = False
        self.selection: set[str] = set()
        self.kind = "全部"
        self.query = ""
        self.cards: list[GroupCard] = []
        self._page = 0
        self._page_size = 50
        self.sort_key = self.settings.get("sort_key", "wasted")
        self.sim_filter = 0
        self.keep_rule = self.settings.get("keep_rule", "best")
        self._protected: dict[str, bool] = {}
        self._last_cleanup = None
        self._cleanup_partial = None
        self._size_map: dict[str, int] = {}
        self._scan_handle = None
        self._render_id = 0
        self._step_state: dict[str, str] = {}
        self._step_labels: dict[str, object] = {}
        self._compare_dialog = None
        self._build()
        self._show_state("empty")

    # ------------------------------------------------------------ 构建
    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        head = QWidget()
        hl = QHBoxLayout(head)
        hl.setContentsMargins(32, 24, 32, 0)
        hl.setSpacing(10)
        col = QVBoxLayout()
        col.setSpacing(4)
        col.addWidget(make_label("扫描结果", "h1"))
        self.subtitle = make_label("还没有扫描结果", "subtitle")
        col.addWidget(self.subtitle)
        hl.addLayout(col, 1)
        self.btn_export = Button("导出报告", "ghost", icon="save", height=38,
                                 icon_size=16, command=self.export)
        self.btn_export.setEnabled(False)
        hl.addWidget(self.btn_export)
        self.btn_rescan = Button("重新扫描", "secondary", icon="refresh",
                                 height=38, icon_size=16,
                                 command=lambda: self.win.show_page("scan"))
        hl.addWidget(self.btn_rescan)
        outer.addWidget(head)

        self.stack = QStackedWidget()
        outer.addWidget(self.stack, 1)
        self._build_empty()
        self._build_scanning()
        self._build_result()
        for view in (self.empty_view, self.scan_view, self.result_view):
            self.stack.addWidget(view)

    def _build_empty(self) -> None:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        inner = QStackedWidget()
        self.empty_default = EmptyState(
            "还没有扫描结果",
            "选择一个文件夹，看看里面有哪些重复的照片、视频和文件。",
            button_text="去选择文件夹", button_icon="folder", kind="default",
            command=lambda: self.win.show_page("scan"))
        self.empty_clean = EmptyState(
            "很干净，没有发现重复文件", "",
            button_text="再次扫描", button_icon="refresh", kind="clean",
            command=lambda: self.win.show_page("scan"))
        inner.addWidget(self.empty_default)
        inner.addWidget(self.empty_clean)
        self.empty_stack = inner
        lay.addWidget(inner, 1)
        self.empty_view = page

    def _build_scanning(self) -> None:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(32, 20, 32, 20)
        lay.setSpacing(0)
        lay.addStretch(1)
        center = QWidget()
        cl = QVBoxLayout(center)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(0)
        cl.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.ring = ProgressRing(size=176, caption="扫描进度")
        cl.addWidget(self.ring, 0, Qt.AlignmentFlag.AlignHCenter)
        cl.addSpacing(14)
        self.scan_title = make_label("正在扫描", "h1")
        self.scan_title.setStyleSheet("font-size: 19px;")
        self.scan_title.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        cl.addWidget(self.scan_title)
        cl.addSpacing(6)
        self.scan_detail = make_label("准备中…", "dim")
        self.scan_detail.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.scan_detail.setWordWrap(True)
        cl.addWidget(self.scan_detail)
        cl.addSpacing(14)
        steps = QWidget()
        self.steps_layout = QHBoxLayout(steps)
        self.steps_layout.setContentsMargins(0, 0, 0, 0)
        self.steps_layout.setSpacing(8)
        self.steps_layout.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.steps_widget = steps
        cl.addWidget(steps)
        cl.addSpacing(18)
        self.cancel_btn = Button("取消扫描", "ghost", icon="stop", height=36,
                                 icon_size=15, command=self.cancel_scan)
        cl.addWidget(self.cancel_btn, 0, Qt.AlignmentFlag.AlignHCenter)
        lay.addWidget(center, 0, Qt.AlignmentFlag.AlignHCenter)
        lay.addStretch(1)
        self.scan_view = page

    def _build_result(self) -> None:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        # 汇总标签
        chips_wrap = QWidget()
        self.chips_layout = QHBoxLayout(chips_wrap)
        self.chips_layout.setContentsMargins(32, 0, 32, 8)
        self.chips_layout.setSpacing(8)
        lay.addWidget(chips_wrap)

        # 彩色分段空间占比仪表条
        self.space_bar_wrap = QWidget()
        sb_lay = QHBoxLayout(self.space_bar_wrap)
        sb_lay.setContentsMargins(32, 0, 32, 10)
        sb_lay.setSpacing(0)
        self.space_bar = QFrame()
        self.space_bar.setFixedHeight(8)
        self.space_bar.setStyleSheet(
            f"background: {theme.palette()['track_off']}; border-radius: 4px;")
        self.space_bar_layout = QHBoxLayout(self.space_bar)
        self.space_bar_layout.setContentsMargins(0, 0, 0, 0)
        self.space_bar_layout.setSpacing(2)
        sb_lay.addWidget(self.space_bar, 1)
        self.space_bar_wrap.setVisible(False)
        lay.addWidget(self.space_bar_wrap)

        # 工具条
        bar = QWidget()
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(32, 0, 32, 12)
        bl.setSpacing(4)
        self.filter_holder = QWidget()
        self.filter_layout = QHBoxLayout(self.filter_holder)
        self.filter_layout.setContentsMargins(0, 0, 0, 0)
        self.filter_layout.setSpacing(0)
        bl.addWidget(self.filter_holder)
        bl.addSpacing(6)
        self.btn_sort = Button("排序", "ghost", icon="sort", height=32,
                               icon_size=14, command=self._sort_menu)
        self.btn_sim_filter = Button("筛选", "ghost", icon="filter", height=32,
                                     icon_size=14, command=self._sim_filter_menu)
        self.btn_keep = Button("保留策略", "ghost", icon="shield", height=32,
                               icon_size=14, command=self._keep_menu)
        self.btn_tool_more = Button("更多", "ghost", icon="more", height=32,
                                    icon_size=14, command=self._tool_more_menu)
        for btn in (self.btn_sort, self.btn_sim_filter, self.btn_keep,
                    self.btn_tool_more):
            bl.addWidget(btn)
        bl.addStretch(1)
        # 分页
        self.pager = QWidget()
        pl = QHBoxLayout(self.pager)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.setSpacing(2)
        self.btn_prev_page = Button("‹", "ghost", height=32, command=lambda: self._change_page(-1))
        self.btn_next_page = Button("›", "ghost", height=32, command=lambda: self._change_page(1))
        self.btn_prev_page.setFixedWidth(30)
        self.btn_next_page.setFixedWidth(30)
        self.page_label = make_label("", "muted")
        pl.addWidget(self.btn_prev_page)
        pl.addWidget(self.page_label)
        pl.addWidget(self.btn_next_page)
        self.pager.setVisible(False)
        bl.addWidget(self.pager)
        bl.addSpacing(6)
        self.search = SearchBox("搜索文件名…", 210)
        self.search.textChanged.connect(self._on_search)
        bl.addWidget(self.search)
        lay.addWidget(bar)

        # 列表
        self.scroll = ScrollBody(page, margins=(32, 0, 32, 24), spacing=10)
        lay.addWidget(self.scroll, 1)

        # 底部操作栏
        bar_frame = QFrame()
        bar_frame.setObjectName("actionBar")
        ab = QHBoxLayout(bar_frame)
        ab.setContentsMargins(32, 12, 32, 12)
        ab.setSpacing(8)
        self.sel_icon = IconLabel("trash", "muted", 16)
        ab.addWidget(self.sel_icon)
        self.sel_label = make_label("尚未选择要清理的文件", "dim")
        ab.addWidget(self.sel_label)
        self.sel_size = make_label("", "h3")
        self.sel_size.setProperty("tone", "green")
        ab.addWidget(self.sel_size)
        ab.addStretch(1)
        self.hint_label = make_label("移入回收站后可随时还原", "faint")
        self.hint_label.setVisible(False)
        ab.addWidget(self.hint_label)
        ab.addSpacing(4)
        self.btn_pick = Button("快捷选择", "ghost", icon="layers", height=38,
                               icon_size=15, command=self._pick_menu)
        self.btn_clear = Button("取消选择", "ghost", height=38,
                                command=self.clear_selection)
        self.btn_more = Button("更多", "ghost", icon="more", height=38,
                               icon_size=15, command=self._footer_more_menu)
        self.btn_delete = Button("移入回收站", "danger", icon="trash",
                                 height=38, icon_size=15, command=self.ask_delete)
        self.btn_delete.setFixedWidth(148)
        for btn in (self.btn_pick, self.btn_clear, self.btn_more, self.btn_delete):
            ab.addWidget(btn)
        # 次要操作收进「更多」菜单，不占底栏；对象保留以便各处状态同步
        self.btn_undo_clean = Button("还原上次清理", "ghost", icon="history",
                                     height=38, icon_size=15,
                                     command=self.undo_clean)
        self.btn_pick_all = Button("全选除保留项", "ghost", icon="check",
                                   height=38, icon_size=15,
                                   command=self.pick_all_but_keep)
        self.btn_hardlink = Button("替换为硬链接", "ghost", icon="link",
                                   height=38, icon_size=15,
                                   command=self.ask_hardlink)
        for btn in (self.btn_delete, self.btn_hardlink, self.btn_clear,
                    self.btn_undo_clean, self.btn_pick_all):
            btn.setEnabled(False)
        lay.addWidget(bar_frame)
        self.result_view = page

    # ------------------------------------------------------------ 状态切换
    def _show_state(self, name: str) -> None:
        widget = {"empty": self.empty_view, "scan": self.scan_view,
                  "result": self.result_view}.get(name, self.empty_view)
        self.stack.setCurrentWidget(widget)

    def on_show(self) -> None:
        pass

    # ------------------------------------------------------------ 扫描控制
    def start_scan(self, options) -> None:
        self.options = options
        self.scanning = True
        self.result = None
        self.busy = False
        self.selection.clear()
        self._size_map = {}
        self.win.scanning = True
        self.win.set_result_count(0)
        self.win.set_status("正在扫描…", "amber", "只读模式 · 不会修改文件")
        self.subtitle.setText(f"正在扫描  {short_root(options.root)}")
        self.btn_export.setEnabled(False)
        self._target = 0.0
        self.ring.reset()
        self.scan_title.setText("正在扫描")
        self.scan_detail.setText("准备中…")
        self.cancel_btn.setText("取消扫描")
        self.cancel_btn.setEnabled(True)
        self._build_steps()
        self._show_state("scan")
        self.search.blockSignals(True)
        self.search.clear()
        self.search.blockSignals(False)
        self.query = ""
        self.kind = "全部"
        self.win.log(f"开始扫描：{options.root}", "info")
        if options.exclude:
            self.win.log(f"排除目录：{', '.join(options.exclude)}", "info")

        def work(handle):
            def progress(stage, done, total, detail):
                handle.report((stage, done, total, detail))

            def log(msg):
                self.win.log(msg, self._guess_level(msg))

            try:
                result = core.scan_folder(options, on_progress=progress,
                                          on_log=log, cancel=handle.cancel)
                return ("done", result)
            except core.ScanCancelled:
                return ("cancelled", None)

        def done(payload):
            tag, result = payload
            if tag == "done":
                self.on_done(result)
            else:
                self.on_cancelled()

        self._scan_handle = self.win.runner.submit(
            work, on_ok=done, on_err=self._scan_failed, on_progress=self.on_progress,
            name="scan")

    @staticmethod
    def _guess_level(msg: str) -> str:
        if any(k in msg for k in ("失败", "错误", "无法", "未安装", "跳过")):
            return "warn"
        if "完成" in msg:
            return "ok"
        return "info"

    def _build_steps(self) -> None:
        while self.steps_layout.count():
            item = self.steps_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._step_labels = {}
        self._step_state = {}
        opts = self.options
        order = [("collect", "收集文件", True),
                 ("exact", "完全重复", bool(opts.exact)),
                 ("photo", "相似照片", bool(opts.photos)),
                 ("video", "重复视频", bool(opts.videos)),
                 ("audio", "重复音乐", bool(getattr(opts, "audio", False))),
                 ("name", "同名相似", bool(opts.names))]
        for i, (key, label, enabled) in enumerate(order):
            if i:
                sep = make_label("›", "faint")
                self.steps_layout.addWidget(sep)
            lab = make_label(f"●  {label}", "muted")
            self.steps_layout.addWidget(lab)
            self._step_labels[key] = lab
            self._step_state[key] = "pending" if enabled else "disabled"
        self._paint_steps()

    def _paint_steps(self) -> None:
        p = theme.palette()
        colors = {"done": p["green"], "current": p["accent"],
                  "pending": p["muted"], "disabled": p["faint"]}
        for key, lab in self._step_labels.items():
            try:
                color = colors.get(self._step_state.get(key, "pending"),
                                   p["muted"])
                lab.setStyleSheet(f"color: {color}; font-size: 12px;")
            except RuntimeError:
                pass

    def on_progress(self, payload) -> None:
        if not self.scanning:
            return
        stage, done, total, detail = payload
        self.scan_detail.setText(str(detail))
        order = ["collect", "exact", "photo", "video", "audio", "name"]
        weights = {"collect": 7, "exact": 25, "photo": 27, "video": 28,
                   "audio": 10, "name": 3}
        opts = self.options
        enabled = ["collect"]
        if opts.exact:
            enabled.append("exact")
        if opts.photos:
            enabled.append("photo")
        if opts.videos:
            enabled.append("video")
        if getattr(opts, "audio", False):
            enabled.append("audio")
        if getattr(opts, "names", False):
            enabled.append("name")
        total_w = sum(weights[k] for k in enabled) or 1
        base = 0
        for k in enabled:
            if k == stage:
                break
            base += weights[k]
        frac = (done / total) if total else 0.35
        frac = max(0.0, min(1.0, frac))
        target = (base + weights.get(stage, 0) * frac) / total_w
        self._target = max(getattr(self, "_target", 0.0), target)
        names = {"collect": "收集文件", "exact": "完全重复", "photo": "相似照片",
                 "video": "重复视频", "audio": "重复音乐", "name": "同名相似"}
        self.scan_title.setText(names.get(stage, "正在扫描"))
        self.ring.set_target(self._target)
        current = order.index(stage) if stage in order else 0
        for key in self._step_labels:
            if self._step_state.get(key) == "disabled":
                continue
            idx = order.index(key)
            if idx < current:
                self._step_state[key] = "done"
            elif key == stage:
                self._step_state[key] = "current"
            else:
                self._step_state[key] = "pending"
        self._paint_steps()

    def cancel_scan(self) -> None:
        if not self.scanning:
            return
        handle = self._scan_handle
        if handle is not None:
            handle.cancel.set()
        self.cancel_btn.setText("正在停止…")
        self.cancel_btn.setEnabled(False)
        self.scan_title.setText("正在停止扫描…")
        self.scan_detail.setText("正在收尾，请稍候")
        self.win.log("用户取消了扫描", "warn")

    def _scan_failed(self, exc, tb) -> None:
        self.on_error(str(exc), tb)

    def on_cancelled(self) -> None:
        self.scanning = False
        self.win.scanning = False
        self.win.set_status("引擎就绪", "green")
        self.btn_export.setEnabled(False)
        self.win.set_result_count(0)
        self.subtitle.setText("扫描已取消")
        self._show_empty("default")
        self._show_state("empty")
        self.win.toast("已取消扫描", "warn")

    def on_error(self, message: str, tb: str) -> None:
        self.scanning = False
        self.win.scanning = False
        self.win.set_status("引擎就绪", "green")
        self.win.log(f"扫描失败：{message}", "err")
        self.win.log(tb, "err")
        self._show_state("empty")
        self._show_empty("default")
        self.win.toast("扫描失败，请查看日志", "err")
        dialogs.alert(self.win, "扫描失败", str(message)[:800], icon="warning")

    def on_done(self, result) -> None:
        self.scanning = False
        self.win.scanning = False
        self.result = result
        self.win.result = result
        try:
            scan_svc.save_scan_history(result)
        except Exception as exc:
            self.win.log(f"扫描历史保存失败：{exc}", "warn")
        self.selection.clear()
        self.keep_rule = self.settings.get("keep_rule", "best")
        self.sort_key = self.settings.get("sort_key", "wasted")
        selection, size_map, protected = scan_svc.prepare_result(
            result, self.keep_rule)
        self.selection = selection
        self._size_map = size_map
        self._protected = protected
        try:
            self._last_cleanup = scan_svc.last_cleanup_manifest()
            self.btn_undo_clean.setEnabled(self._last_cleanup is not None)
        except Exception:
            pass
        self.win.set_status("引擎就绪", "green")
        self.win.set_result_count(result.total_groups)
        self.subtitle.setText(
            f"{short_root(result.root)}    ·    {result.file_count:,} 个文件"
            f"    ·    {result.elapsed:.1f} 秒")
        self.win.log(f"结果已就绪：{result.total_groups} 组 · "
                     f"{result.total_files} 个文件", "ok")
        if result.bad_photos or result.bad_videos:
            self.win.log(f"有 {result.bad_photos + result.bad_videos} 个文件无法解析，已跳过",
                         "warn")
        if not result.groups:
            self._show_state("empty")
            self.subtitle.setText(
                f"{short_root(result.root)}    ·    {result.file_count:,} 个文件")
            self._show_clean(result)
            self.win.toast("扫描完成，没有发现重复文件", "ok")
            return
        self._show_state("result")
        self.kind = "全部"
        self.query = ""
        self.search.blockSignals(True)
        self.search.clear()
        self.search.blockSignals(False)
        self.btn_export.setEnabled(True)
        self._rebuild_filters()
        self._update_summary()
        self._render_groups()
        self._update_footer()
        self.scroll.scroll_to_top()
        self.win.toast(f"扫描完成 · 找到 {result.total_groups} 组重复", "ok")

    def _show_empty(self, mode: str, result=None) -> None:
        if mode == "clean":
            text = ""
            if result is not None:
                text = (f"检查了 {result.file_count:,} 个文件，"
                        f"共 {core.human_size(result.total_size)}")
            self.empty_clean.set_texts("很干净，没有发现重复文件", text)
            self.empty_stack.setCurrentWidget(self.empty_clean)
        else:
            self.empty_default.set_texts(
                "还没有扫描结果",
                "选择一个文件夹，看看里面有哪些重复的照片、视频和文件。")
            self.empty_stack.setCurrentWidget(self.empty_default)

    def _show_clean(self, result) -> None:
        self._show_empty("clean", result)

    # ------------------------------------------------------------ 汇总 / 过滤
    def _update_summary(self) -> None:
        if not self.result:
            return
        while self.chips_layout.count():
            item = self.chips_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        r = self.result
        data = [
            ("layers", f"{r.total_groups} 组重复", "accent", "accent_dim"),
            ("document", f"{r.total_files} 个文件", "text_dim", "chip_bg"),
            ("shield", f"可释放 {core.human_size(r.total_wasted)}", "green", "green_dim"),
            ("clock", f"{r.elapsed:.1f} 秒", "muted", "chip_bg"),
        ]
        for icon, text, color, bg in data:
            self.chips_layout.addWidget(Chip(text, icon=icon, color=color, bg=bg))
        if r.bad_photos or r.bad_videos:
            skipped = r.bad_photos + r.bad_videos
            self.chips_layout.addWidget(Chip(
                f"{skipped} 个无法解析", icon="warning", color="amber",
                bg="amber_dim"))
        self.chips_layout.addStretch(1)
        self._refresh_space_bar()

    def _refresh_space_bar(self) -> None:
        while self.space_bar_layout.count():
            item = self.space_bar_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        if not self.result or not getattr(self.result, "groups", None):
            self.space_bar_wrap.setVisible(False)
            return
        totals: dict[str, int] = {}
        for g in self.result.groups:
            if len(g.items) < 2:
                continue
            keep_idx = min(max(0, g.keep), len(g.items) - 1)
            reclaim = sum(it.size for i, it in enumerate(g.items) if i != keep_idx)
            if reclaim > 0:
                totals[g.kind] = totals.get(g.kind, 0) + reclaim
        grand = sum(totals.values())
        if grand <= 0:
            self.space_bar_wrap.setVisible(False)
            return
        color_map = {
            core.KIND_EXACT: "accent",
            core.KIND_PHOTO: "amber",
            core.KIND_VIDEO: "violet",
            core.KIND_AUDIO: "teal",
            core.KIND_FORMAT: "blue",
            core.KIND_NAME: "pink",
            core.KIND_DIR: "orange",
            core.KIND_ARCHIVE: "cyan",
        }
        p = theme.palette()
        for kind, val in sorted(totals.items(), key=lambda kv: -kv[1]):
            seg = QFrame()
            seg.setFixedHeight(8)
            c = p.get(color_map.get(kind, "accent"), p["accent"])
            seg.setStyleSheet(f"background: {c}; border-radius: 3px;")
            seg.setToolTip(f"{kind}：可释放 {core.human_size(val)} ({val * 100 / grand:.0f}%)")
            self.space_bar_layout.addWidget(seg, max(1, int(val * 1000 / grand)))
        self.space_bar_wrap.setVisible(True)

    def _rebuild_filters(self) -> None:
        while self.filter_layout.count():
            item = self.filter_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self.filter_seg = None
        if not self.result:
            return
        counts = self.result.counts()
        total = len(self.result.groups)
        options = [("全部", f"全部 {total}")]
        for kind in core.KIND_ORDER:
            n = counts[kind]["groups"]
            if n:
                options.append((kind, f"{kind} {n}"))
        values = [o[0] for o in options]
        if self.kind not in values:
            self.kind = "全部"
        self.filter_seg = Segmented(options, value=self.kind, compact=True,
                                    command=self._on_filter)
        self.filter_layout.addWidget(self.filter_seg)

    def _on_filter(self, value) -> None:
        self.kind = value
        self._page = 0
        self._render_groups()
        self.scroll.scroll_to_top()

    def _on_search(self, value: str) -> None:
        self.query = value
        self._page = 0
        self._render_groups()
        self.scroll.scroll_to_top()

    def _visible_groups(self):
        if not self.result:
            return []
        q = self.query.lower().strip()
        out = []
        for g in self.result.groups:
            if self.kind != "全部" and g.kind != self.kind:
                continue
            if q and not any(q in item.name.lower() for item in g.items):
                continue
            if self.sim_filter == 90 and g.similarity < 90:
                continue
            if self.sim_filter == 80 and not (80 <= g.similarity < 90):
                continue
            if self.sim_filter == 1 and g.similarity >= 80:
                continue
            out.append(g)
        if self.sort_key == "shot_time":
            out.sort(key=lambda g: min((i.mtime for i in g.items), default=0))
        elif self.sort_key == "similarity":
            out.sort(key=lambda g: (-g.similarity, -g.wasted))
        elif self.sort_key == "files":
            out.sort(key=lambda g: (-len(g.items), -g.wasted))
        elif self.sort_key == "name":
            out.sort(key=lambda g: g.items[0].name.lower())
        else:
            out.sort(key=lambda g: -g.wasted)
        return out

    # ------------------------------------------------------------ 渲染
    def _clear_cards(self) -> None:
        self.cards = []
        layout = self.scroll.body
        while layout.count():
            item = layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()

    def _render_groups(self) -> None:
        self._render_id += 1
        self._clear_cards()
        groups = self._visible_groups()
        total = len(groups)
        pages = max(1, (total + self._page_size - 1) // self._page_size)
        self._page = min(max(0, self._page), pages - 1)
        page_groups = groups[self._page * self._page_size:
                             (self._page + 1) * self._page_size]
        self._update_pager(total, pages)
        if not page_groups:
            empty = EmptyState("没有匹配的结果", "换个分类，或者清空搜索关键词试试。")
            self.scroll.body.addWidget(empty, 1)
            return
        for g in page_groups:
            card = GroupCard(self.scroll.content, self.win, self, g)
            self.scroll.body.addWidget(card)
            self.cards.append(card)

    def _change_page(self, delta: int) -> None:
        total = len(self._visible_groups())
        pages = max(1, (total + self._page_size - 1) // self._page_size)
        new = min(max(0, self._page + delta), pages - 1)
        if new == self._page:
            return
        self._page = new
        self._render_groups()
        self.scroll.scroll_to_top()

    def _update_pager(self, total: int, pages: int) -> None:
        if pages <= 1:
            self.pager.setVisible(False)
            return
        self.pager.setVisible(True)
        self.page_label.setText(f"第 {self._page + 1}/{pages} 页 · 共 {total} 组")
        self.btn_prev_page.setEnabled(self._page > 0)
        self.btn_next_page.setEnabled(self._page < pages - 1)

    # ------------------------------------------------------------ 选择
    def is_selected(self, key: str) -> bool:
        return key in self.selection

    def _selected_count_in(self, group) -> int:
        return sum(1 for item in group.items if str(item.path) in self.selection)

    def toggle_item(self, card, index: int) -> None:
        group = card.group
        if group.kind == core.KIND_DIR:
            self.win.toast("重复目录仅作提示，不能直接清理", "warn")
            return
        item = group.items[index]
        key = str(item.path)
        if index == group.keep:
            self.win.toast("这是当前保留的文件；要删它，先把别的文件设为保留",
                           "warn", 2600)
            return
        if key in self.selection:
            self.selection.discard(key)
        else:
            if item.protected or self._protected.get(key):
                self.win.toast("该文件在保护文件夹内，不会被清理", "warn")
                return
            if self._selected_count_in(group) >= len(group.items) - 1:
                self.win.toast("每组至少保留一个文件", "warn")
                return
            self.selection.add(key)
        card.refresh()
        self._update_footer()

    def set_keep(self, card, index: int) -> None:
        group = card.group
        group.keep = index
        self.selection -= {str(i.path) for i in group.items}
        self.selection |= group.default_selection()
        card.refresh()
        self._update_footer()
        self.win.toast(f"已保留「{group.items[index].name}」", "ok", 1800)

    def reset_group(self, card) -> None:
        group = card.group
        root = self.result.root if self.result else None
        group.keep = core._pick_keep(group.kind, group.items, self.keep_rule, root)
        self.selection -= {str(i.path) for i in group.items}
        self.selection |= group.default_selection()
        card.refresh()
        self._update_footer()

    def clear_group(self, card) -> None:
        group = card.group
        self.selection -= {str(i.path) for i in group.items}
        card.refresh()
        self._update_footer()

    def clear_selection(self) -> None:
        self.selection.clear()
        for card in self.cards:
            card.refresh()
        self._update_footer()

    def _update_footer(self) -> None:
        selected = [p for p in self.selection if p in self._size_map]
        n = len(selected)
        size = sum(self._size_map.get(p, 0) for p in selected)
        if n:
            self.sel_icon.set_color("red")
            self.sel_label.setText(f"已选 {n} 个文件")
            self.sel_label.setProperty("tone", "default")
            self.sel_label.setStyleSheet(f"color: {theme.palette()['text']};")
            self.sel_size.setText(f"可释放 {core.human_size(size)}")
            self.hint_label.setVisible(True)
        else:
            self.sel_icon.set_color("muted")
            self.sel_label.setText("尚未选择要清理的文件")
            self.sel_label.setStyleSheet(
                f"color: {theme.palette()['text_dim']};")
            self.sel_size.setText("")
            self.hint_label.setVisible(False)
        can = n > 0 and not self.busy
        self.btn_delete.setEnabled(can)
        self.btn_hardlink.setEnabled(can)
        self.btn_clear.setEnabled(can)

    def show_tile_menu(self, card, index: int, global_pos) -> None:
        item = card.group.items[index]
        menu = QMenu(self)
        act = menu.addAction("设为保留项")
        act.triggered.connect(lambda: self.set_keep(card, index))
        act = menu.addAction("对比这个文件")
        act.triggered.connect(lambda: self.open_compare(card, index))
        act = menu.addAction("取消本组选择")
        act.triggered.connect(lambda: self.clear_group(card))
        menu.addSeparator()
        act = menu.addAction("打开文件")
        act.triggered.connect(lambda: self.win.open_file(item.path))
        act = menu.addAction("在资源管理器中显示")
        act.triggered.connect(lambda: self.win.reveal_file(item.path))
        act = menu.addAction("复制完整路径")
        act.triggered.connect(lambda: self.win.copy_text(str(item.path)))
        menu.exec(global_pos)

    # ------------------------------------------------------------ 菜单
    def _popup_above(self, button, menu: QMenu) -> None:
        """底栏按钮的菜单向上弹，避免落到窗口外面。"""
        menu.adjustSize()
        pos = button.mapToGlobal(button.rect().topLeft())
        menu.exec(QPoint(pos.x(), pos.y() - menu.sizeHint().height() - 6))

    def _tool_more_menu(self) -> None:
        menu = QMenu(self)
        act = menu.addAction("保留预览")
        act.triggered.connect(self._keep_preview)
        act = menu.addAction("扫描历史")
        act.triggered.connect(self._scan_history_dialog)
        menu.exec(self.btn_tool_more.mapToGlobal(
            self.btn_tool_more.rect().bottomLeft()))

    def _footer_more_menu(self) -> None:
        menu = QMenu(self)
        has_sel = bool(self.selection) and not self.busy
        act = menu.addAction("全选除保留项")
        act.setEnabled(not self.busy)
        act.triggered.connect(self.pick_all_but_keep)
        act = menu.addAction("替换为硬链接…")
        act.setEnabled(has_sel)
        act.triggered.connect(self.ask_hardlink)
        menu.addSeparator()
        act = menu.addAction("还原上次清理")
        act.setEnabled(self._last_cleanup is not None and not self.busy)
        act.triggered.connect(self.undo_clean)
        self._popup_above(self.btn_more, menu)

    # ------------------------------------------------------------ 排序 / 保留策略
    def _sort_menu(self) -> None:
        options = [("按可释放空间", "wasted"), ("按相似度", "similarity"),
                   ("按文件数", "files"), ("按文件名", "name"),
                   ("按拍摄时间", "shot_time")]
        menu = QMenu(self)
        for label, key in options:
            act = menu.addAction(label)
            act.triggered.connect(lambda _=False, k=key: self._set_sort(k))
        menu.exec(self.btn_sort.mapToGlobal(self.btn_sort.rect().bottomLeft()))

    def _set_sort(self, key: str) -> None:
        self.sort_key = key
        self.settings["sort_key"] = key
        self.settings.save()
        self._render_groups()
        self.scroll.scroll_to_top()
        self.win.toast("已重新排序", "info", 1400)

    def _sim_filter_menu(self) -> None:
        options = [("全部相似度", 0), ("相似度 ≥90%", 90),
                   ("相似度 80–89%", 80), ("相似度 <80%", 1)]
        menu = QMenu(self)
        for label, key in options:
            act = menu.addAction(label)
            act.triggered.connect(lambda _=False, k=key: self._set_sim_filter(k))
        menu.exec(self.btn_sim_filter.mapToGlobal(
            self.btn_sim_filter.rect().bottomLeft()))

    def _set_sim_filter(self, value: int) -> None:
        self.sim_filter = value
        self._page = 0
        self._render_groups()
        self.scroll.scroll_to_top()
        labels = {0: "全部相似度", 90: "相似度 ≥90%", 80: "相似度 80–89%",
                  1: "相似度 <80%"}
        self.win.toast(f"已筛选：{labels.get(value, '全部')}", "info", 1400)

    def _keep_preview(self) -> None:
        if not self.result or not self.result.groups:
            self.win.toast("还没有扫描结果", "info")
            return
        lines = []
        for i, g in enumerate(self.result.groups[:20], 1):
            keep_idx = core._pick_keep(g.kind, g.items, self.keep_rule,
                                       self.result.root)
            keep_item = g.items[keep_idx] if 0 <= keep_idx < len(g.items) else None
            if keep_item is None:
                continue
            lines.append(f"{i}. {g.kind}（相似度 {g.similarity}%）：保留 {keep_item.name}")
        if len(self.result.groups) > 20:
            lines.append(f"…共 {len(self.result.groups)} 组，只显示前 20 组")
        label = core.KEEP_RULE_LABELS.get(self.keep_rule, self.keep_rule)
        dialogs.alert(self.win, f"保留预览（{label}）",
                      "\n".join(lines) or "没有可预览的组", icon="info")

    def _scan_history_dialog(self) -> None:
        hist = tools.list_scan_history()
        if not hist:
            self.win.toast("还没有扫描历史", "info")
            return
        lines = []
        for i, (path, root, when, n) in enumerate(hist[:10], 1):
            lines.append(f"{i}. {when} · {n} 组 · {root}")
        if len(hist) > 10:
            lines.append(f"…共 {len(hist)} 份，只显示最新 10 份")
        lines.append("")
        lines.append("对比方法：选最新两份，自动算新增/消失的组。")
        if len(hist) >= 2:
            try:
                old = tools.load_scan_history(hist[1][0])
                new = tools.load_scan_history(hist[0][0])
                added, removed, kept = tools.compare_scans(old, new)
                lines.append(f"最新两份对比：新增 {len(added)} 组，消失 {len(removed)} 组，"
                             f"还在 {len(kept)} 组")
            except Exception as exc:
                lines.append(f"对比失败：{exc}")
        dialogs.alert(self.win, "扫描历史", "\n".join(lines), icon="info")

    def _keep_menu(self) -> None:
        menu = QMenu(self)
        for key, label in core.KEEP_RULE_LABELS.items():
            act = menu.addAction(label)
            act.triggered.connect(lambda _=False, k=key: self._set_keep_rule(k))
        menu.exec(self.btn_keep.mapToGlobal(self.btn_keep.rect().bottomLeft()))

    def _set_keep_rule(self, rule: str) -> None:
        self.keep_rule = rule
        self.settings["keep_rule"] = rule
        self.settings.save()
        if self.result:
            self.selection = scan_svc.reapply_keep_rule(self.result, rule)
            for card in self.cards:
                card.refresh()
            self._update_footer()
        self.win.toast(
            f"保留策略：{core.KEEP_RULE_LABELS.get(rule, rule)}", "info")

    # ------------------------------------------------------------ 快捷选择
    def _pick_menu(self) -> None:
        menu = QMenu(self)
        for label, icon, cb in (
                ("全选除保留项", "check", self.pick_all_but_keep),
                ("只选相似度 ≥ 90%", "layers",
                 lambda: self.pick_by_similarity(90)),
                ("只选完全重复", "document",
                 lambda: self.pick_by_kind(core.KIND_EXACT)),
                (None, None, None),
                ("取消选择", "refresh", self.clear_selection)):
            if label is None:
                menu.addSeparator()
                continue
            act = menu.addAction(label)
            act.triggered.connect(lambda _=False, f=cb: f())
        self._popup_above(self.btn_pick, menu)

    def _select_visible(self, predicate) -> None:
        self.selection.clear()
        for group in self._visible_groups():
            if group.kind == core.KIND_DIR:
                continue
            if not predicate(group):
                continue
            for index, item in enumerate(group.items):
                if index == group.keep or item.protected:
                    continue
                self.selection.add(str(item.path))
        for card in self.cards:
            card.refresh()
        self._update_footer()

    def pick_all_but_keep(self) -> None:
        self._select_visible(lambda g: True)

    def pick_by_similarity(self, threshold: int) -> None:
        self._select_visible(
            lambda g: g.kind != core.KIND_NAME and g.similarity >= threshold)

    def pick_by_kind(self, kind: str) -> None:
        self._select_visible(lambda g: g.kind == kind)

    # ------------------------------------------------------------ 对比 / 还原
    def open_compare(self, card, right_index=None):
        group = getattr(card, "group", None)
        if not group or len(group.items) < 2:
            return None
        dialog = CompareDialog(self.win, group, options=self.options)
        if right_index is not None and right_index != group.keep:
            dialog.right_index = right_index
            dialog._load()
        dialog.show()
        self._compare_dialog = dialog
        self.win.log(f"对比：{group.kind} · {len(group.items)} 个文件", "info")
        return dialog

    def undo_clean(self) -> None:
        if self.busy:
            return
        path = self._last_cleanup or scan_svc.last_cleanup_manifest()
        if not path or not Path(path).exists():
            self.win.toast("没有可以撤销的清理记录", "info")
            self.btn_undo_clean.setEnabled(False)
            return
        try:
            data = tools.read_manifest(path)
        except Exception:
            self.win.toast("清理记录损坏，无法还原", "err")
            return
        if not isinstance(data, dict) or not isinstance(data.get("items", []), list):
            self.win.toast("清理记录损坏，无法还原", "err")
            return
        items = data.get("items", [])
        recycle_paths = [r.get("src") for r in items
                         if isinstance(r, dict) and r.get("act") == "recycle"
                         and r.get("src")]
        hardlink_records = [r for r in items
                            if isinstance(r, dict) and r.get("act") == "hardlink"
                            and r.get("src") and r.get("dst")]
        if not recycle_paths and not hardlink_records:
            self.win.toast("这次清理没有可还原的文件", "info")
            return
        parts = []
        if recycle_paths:
            parts.append(f"把 {len(recycle_paths)} 个文件从回收站还原到原位置")
        if hardlink_records:
            parts.append(f"把 {len(hardlink_records)} 个硬链接恢复成普通文件")
        detail = "；".join(parts) + "。\n"
        if recycle_paths:
            detail += "如果原位置已有同名文件，会跳过而不是覆盖。"
        if dialogs.confirm(self.win, "撤销上次清理", detail, ok_text="还原",
                           cancel_text="取消", icon="history") != "ok":
            return
        self.busy = True
        self.btn_undo_clean.setEnabled(False)
        self.win.set_status("正在还原…", "amber", "从回收站还原文件")
        all_paths = recycle_paths + [r["src"] for r in hardlink_records]

        def work(_h):
            return scan_svc.restore_manifest(Path(path))

        def done(payload):
            restored, failed = payload
            self.on_cleanup_restored(restored, failed)

        def fail(exc, _tb):
            self.win.log(f"还原失败：{exc}", "err")
            self.on_cleanup_restored([], all_paths)

        self.win.runner.submit(work, on_ok=done, on_err=fail, name="cleanup-undo")

    def on_cleanup_restored(self, restored, failed) -> None:
        self.busy = False
        self.win.set_status("引擎就绪", "green")
        self.win.log(f"还原完成：{len(restored)} 个成功，{len(failed)} 个失败",
                     "ok" if not failed else "warn")
        if restored:
            self._last_cleanup = None
            self.win.toast(f"已还原 {len(restored)} 个文件，重新扫描即可看到", "ok")
        else:
            self.btn_undo_clean.setEnabled(False)
        if failed:
            names = "\n".join(Path(p).name for p in failed[:6])
            dialogs.alert(self.win, f"{len(failed)} 个文件未还原",
                          f"可能已被移出回收站，或原位置已有同名文件。\n\n{names}",
                          icon="warning")

    # ------------------------------------------------------------ 导出
    def export(self) -> None:
        if not self.result or not self.result.groups:
            return
        initial = f"重复文件报告_{datetime.now():%Y%m%d_%H%M}.csv"
        path, _ = QFileDialog.getSaveFileName(
            self, "导出检测报告", initial,
            "CSV 表格 (*.csv);;JSON 报告 (*.json)")
        if not path:
            return
        try:
            scan_svc.export_report(path, self.result)
            self.win.toast("报告已导出", "ok")
            self.win.log(f"报告已导出：{path}", "ok")
        except Exception as exc:
            dialogs.alert(self.win, "导出失败", str(exc), icon="warning")

    # ------------------------------------------------------------ 清理
    def ask_delete(self) -> None:
        if self.busy:
            return
        paths = [p for p in self.selection if p in self._size_map]
        if not paths:
            self.win.toast("还没有选择要清理的文件", "warn")
            return
        size = sum(self._size_map[p] for p in paths)
        choice = dialogs.confirm(
            self.win, "清理这些重复文件？",
            f"即将处理 {len(paths)} 个文件，预计释放 {core.human_size(size)}。\n"
            f"每组都会至少留下一个文件。",
            ok_text="移入回收站", cancel_text="取消", extra_text="永久删除…",
            danger=True, icon="trash",
            note="移到回收站的文件可以随时还原；不会影响未勾选的文件。")
        if choice == "ok":
            self._delete(paths, recycle=True)
        elif choice == "extra":
            again = dialogs.confirm(
                self.win, "永久删除？",
                f"这 {len(paths)} 个文件将被直接删除，不会进入回收站，也无法恢复。",
                ok_text="永久删除", cancel_text="返回", danger=True,
                icon="warning",
                note="建议优先使用「移入回收站」，确认无误后再清空回收站。")
            if again == "ok":
                self._delete(paths, recycle=False)

    def _delete(self, paths: list[str], recycle: bool) -> None:
        allowed, blocked = scan_svc.blocked_for_cleanup(
            self.result, paths, self._protected)
        paths = allowed
        if not paths:
            self.win.toast("所选文件都在保护文件夹内、属于保留项或是重复目录，已取消",
                           "warn")
            return
        if blocked:
            self.win.log(f"已跳过 {len(blocked)} 个保护/保留/目录项", "warn")
        if recycle:
            ok, not_recyclable = core.recycle_capable(paths)
            if not_recyclable:
                names = "\n".join(f"{Path(p).name}：{why}"
                                  for p, why in not_recyclable[:5])
                more = (f"\n… 还有 {len(not_recyclable) - 5} 个"
                        if len(not_recyclable) > 5 else "")
                choice = dialogs.confirm(
                    self.win, f"{len(not_recyclable)} 个文件无法进入回收站",
                    f"这些位置没有可用的回收站：\n{names}{more}\n\n"
                    "继续只会处理其余文件；坚持处理这些的话，它们会被永久删除"
                    "且无法恢复。",
                    ok_text="跳过它们", cancel_text="取消",
                    extra_text="仍然永久删除…", danger=True, icon="warning")
                if choice == "extra":
                    again = dialogs.confirm(
                        self.win, "永久删除这些文件？",
                        f"{len(not_recyclable)} 个文件将直接删除，"
                        "不会进入回收站，也无法恢复。",
                        ok_text="永久删除", cancel_text="返回", danger=True,
                        icon="warning",
                        note="建议先移到 NTFS 盘或开启回收站后再清理。")
                    if again == "ok":
                        self._delete([p for p, _ in not_recyclable],
                                     recycle=False)
                elif choice != "ok":
                    return
                paths = ok
                if not paths:
                    self.win.toast("没有可以安全移入回收站的文件", "warn")
                    return
        # 先按计划写一份记录：删一半被杀也能撤销已进回收站的部分
        try:
            planned = [{"act": "recycle" if recycle else "delete",
                        "src": p, "size": self._size_map.get(p, 0)}
                       for p in paths]
            self._cleanup_partial = tools.save_manifest(
                "cleanup", self.result.root if self.result else Path("."),
                planned)
        except Exception:
            self._cleanup_partial = None
        self.busy = True
        self.btn_delete.setText("正在处理…")
        self.btn_delete.setEnabled(False)
        self.btn_clear.setEnabled(False)
        self.win.set_status("正在清理…", "amber", "移入回收站" if recycle else "永久删除")
        self.win.log(("移入回收站" if recycle else "永久删除") +
                     f"：{len(paths)} 个文件，"
                     f"{core.human_size(sum(self._size_map.get(p, 0) for p in paths))}",
                     "warn")

        def work(_h):
            return scan_svc.delete_paths(paths, recycle)

        def done(payload):
            deleted, failed = payload
            self.on_deleted(deleted, failed, recycle)

        def fail(exc, _tb):
            self.win.log(f"清理失败：{exc}", "err")
            self.on_deleted([], list(paths), recycle)

        self.win.runner.submit(work, on_ok=done, on_err=fail, name="delete")

    def on_deleted(self, deleted, failed, recycle: bool) -> None:
        self.busy = False
        self.btn_delete.setText("移入回收站")
        self.win.set_status("引擎就绪", "green")
        deleted_set = set(deleted)
        freed = sum(self._size_map.get(p, 0) for p in deleted_set)
        recycled, gone = (set(deleted), set()) if recycle else (set(), set())
        if deleted and recycle:
            try:
                recycled, gone = core.verify_recycled(deleted)
            except Exception:
                recycled, gone = set(deleted), set()
        if gone:
            self.win.log(f"注意：{len(gone)} 个文件没有进入回收站，已被永久删除",
                         "err")
            names = "\n".join(Path(p).name for p in list(gone)[:6])
            try:
                dialogs.alert(self.win, f"{len(gone)} 个文件未进入回收站",
                              "回收站被关闭或超出配额，这些文件已被永久删除，"
                              "无法还原。\n\n" + names, icon="warning")
            except Exception:
                pass
        if deleted:
            try:
                records = [{"act": "recycle" if p in recycled else "delete",
                            "src": p, "size": self._size_map.get(p, 0)}
                           for p in deleted]
                if self._cleanup_partial is not None:
                    tools.rewrite_manifest(self._cleanup_partial, records)
                    self._last_cleanup = self._cleanup_partial
                else:
                    self._last_cleanup = tools.save_manifest(
                        "cleanup", self.result.root if self.result else Path("."),
                        records)
                self.btn_undo_clean.setEnabled(bool(recycled))
            except Exception:
                pass
        self._cleanup_partial = None
        self.win.log(f"清理完成：成功 {len(deleted)} 个，失败 {len(failed)} 个",
                     "ok" if not failed else "warn")
        if deleted:
            remain = self._prune_removed(deleted_set)
            if not remain:
                self.win.toast(f"已清理 {len(deleted)} 个文件", "ok")
                return
            self.win.toast(f"已清理 {len(deleted)} 个文件，释放 "
                           f"{core.human_size(freed)}", "ok")
        else:
            self._update_footer()
        if failed:
            names = "\n".join(Path(p).name for p in failed[:8])
            more = f"\n… 还有 {len(failed) - 8} 个" if len(failed) > 8 else ""
            dialogs.alert(self.win, f"{len(failed)} 个文件未能处理",
                          f"可能是权限、只读或文件被占用。\n\n{names}{more}",
                          icon="warning")

    def _prune_removed(self, removed_set: set) -> bool:
        remain = scan_svc.prune_removed(self.result, removed_set, self.keep_rule)
        self.selection -= removed_set
        for group in remain:
            if 0 <= group.keep < len(group.items):
                self.selection.discard(str(group.items[group.keep].path))
        for item in list(self._size_map):
            if item in removed_set:
                self._size_map.pop(item, None)
        self.win.set_result_count(len(remain))
        self._rebuild_filters()
        self._update_summary()
        self._render_groups()
        self._update_footer()
        if not remain:
            self._show_state("empty")
            self._show_clean(self.result)
            self.subtitle.setText(
                f"{short_root(self.result.root)}    ·    已清理完毕")
        return bool(remain)

    # ------------------------------------------------------------ 硬链接
    def ask_hardlink(self) -> None:
        if self.busy:
            return
        paths = [p for p in self.selection if p in self._size_map]
        if not paths:
            self.win.toast("还没有选择要处理的文件", "warn")
            return
        size = sum(self._size_map[p] for p in paths)
        choice = dialogs.confirm(
            self.win, "把副本替换为硬链接？",
            f"即将处理 {len(paths)} 个文件，共 {core.human_size(size)}。\n"
            f"副本会被删掉，并在原位置建一个指向保留文件的硬链接：\n"
            f"文件看起来还在，磁盘只占一份。跨盘的副本会跳过。",
            ok_text="替换为硬链接", cancel_text="取消", icon="link",
            note="硬链接可以随时撤销：恢复成普通文件，内容不变。")
        if choice == "ok":
            self._hardlink(paths)

    def _hardlink(self, paths: list[str]) -> None:
        allowed, blocked, keep_of = scan_svc.hardlink_plan(
            self.result, paths, self._protected)
        paths = allowed
        if not paths:
            self.win.toast("所选文件都在保护文件夹内、属于保留项或是目录，已取消",
                           "warn")
            return
        if blocked:
            self.win.log(f"已跳过 {len(blocked)} 个保护/保留文件", "warn")
        planned = [{"act": "hardlink", "src": p,
                    "dst": keep_of.get(p, ""), "size": self._size_map.get(p, 0)}
                   for p in paths if keep_of.get(p)]
        if not planned:
            self.win.toast("所选文件没有对应的保留文件，已取消", "warn")
            return
        try:
            self._cleanup_partial = tools.save_manifest(
                "cleanup", self.result.root if self.result else Path("."),
                planned)
        except Exception:
            self._cleanup_partial = None
        self.busy = True
        self.btn_hardlink.setText("正在处理…")
        self.btn_hardlink.setEnabled(False)
        self.btn_delete.setEnabled(False)
        self.btn_clear.setEnabled(False)
        self.win.set_status("正在替换硬链接…", "amber", "副本替换为硬链接")
        self.win.log(f"替换为硬链接：{len(planned)} 个文件，"
                     f"{core.human_size(sum(self._size_map.get(p, 0) for p in paths))}",
                     "warn")

        def work(_h):
            linked, failed = [], []
            by_keep: dict[str, list[str]] = {}
            for record in planned:
                by_keep.setdefault(record["dst"], []).append(record["src"])
            err = None
            try:
                for keep_path, dups in by_keep.items():
                    ok, bad = core.hardlink_replace(keep_path, dups)
                    linked.extend(ok)
                    failed.extend(bad)
            except Exception as exc:
                err = exc
                done_set = set(linked)
                rest = [r["src"] for r in planned
                        if r["src"] not in done_set and r["src"] not in set(failed)]
                failed.extend(rest)
            if err is not None:
                self.win.log(f"硬链接替换失败：{err}", "err")
            done_records = [r for r in planned if r["src"] in set(linked)]
            return linked, failed, done_records

        def done(payload):
            linked, failed, records = payload
            self.on_hardlinked(linked, failed, records)

        def fail(exc, _tb):
            self.on_hardlinked([], [r["src"] for r in planned], [])

        self.win.runner.submit(work, on_ok=done, on_err=fail, name="hardlink")

    def on_hardlinked(self, linked, failed, records) -> None:
        self.busy = False
        self.btn_hardlink.setText("替换为硬链接")
        self.win.set_status("引擎就绪", "green")
        linked_set = set(linked)
        freed = sum(self._size_map.get(p, 0) for p in linked_set)
        if linked:
            try:
                if self._cleanup_partial is not None:
                    tools.rewrite_manifest(self._cleanup_partial, records)
                    self._last_cleanup = self._cleanup_partial
                else:
                    self._last_cleanup = tools.save_manifest(
                        "cleanup", self.result.root if self.result else Path("."),
                        records)
                self.btn_undo_clean.setEnabled(True)
            except Exception:
                pass
        self._cleanup_partial = None
        self.win.log(f"硬链接替换完成：成功 {len(linked)} 个，失败 {len(failed)} 个",
                     "ok" if not failed else "warn")
        if linked:
            remain = self._prune_removed(linked_set)
            if not remain:
                self.win.toast(f"已替换 {len(linked)} 个文件为硬链接", "ok")
                return
            self.win.toast(f"已替换 {len(linked)} 个文件为硬链接，释放 "
                           f"{core.human_size(freed)}", "ok")
        else:
            self._update_footer()
        if failed:
            names = "\n".join(Path(p).name for p in failed[:8])
            more = f"\n… 还有 {len(failed) - 8} 个" if len(failed) > 8 else ""
            dialogs.alert(self.win, f"{len(failed)} 个文件未能处理",
                          f"可能是跨盘、权限或文件被占用。\n\n{names}{more}",
                          icon="warning")

    # ------------------------------------------------------------ 主题
    def refresh_theme(self) -> None:
        self._paint_steps()
        if self.result and self.result.groups:
            self._update_footer()
        else:
            self.sel_label.setStyleSheet(
                f"color: {theme.palette()['text_dim']};")
