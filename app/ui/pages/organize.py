"""文件整理页：按类型或日期归到子文件夹，预览计划、执行、撤销。"""
from __future__ import annotations

import os
from pathlib import Path

import dedup_core as core
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QLineEdit, QVBoxLayout,
                               QWidget)

from ...core.runtime import short_root
from ...services import organize as org_svc
from .. import dialogs
from ..widgets import (Button, Card, Chip, IconLabel, PathCard, Segmented,
                       ToggleSwitch, make_divider, make_label, section_header)
from .base import Page, ScrollBody, footer_bar, make_header


class OrganizePage(Page):
    def __init__(self, win, parent=None):
        super().__init__(win, parent)
        self.plan_rows = []
        self.summary = {}
        self.root = None
        self.busy = False
        self._build()

    # ------------------------------------------------------------ 构建
    def _build(self) -> None:
        st = self.settings
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.scroll = ScrollBody(self, margins=(32, 24, 32, 20), spacing=14)
        outer.addWidget(self.scroll, 1)
        body = self.scroll.body

        self.undo_btn = Button("撤销上次整理", "ghost", icon="history",
                               height=38, icon_size=16, command=self.undo)
        body.addWidget(make_header(
            "文件整理", "按类型或日期把文件归到子文件夹，可随时撤销。",
            right=self.undo_btn))

        self.path_card = PathCard(
            "要整理的文件夹", "整理只影响这个文件夹内部",
            button_text="选择文件夹", icon="folder")
        self.path_card.set_text(st.get("org_dir") or st.get("last_dir", ""))
        self.path_card.submitted.connect(self.preview)
        self.path_card.browse_clicked.connect(self._browse)
        body.addWidget(self.path_card)

        options = QHBoxLayout()
        options.setSpacing(16)
        body.addLayout(options)

        # ---- 左：整理方式
        left = Card(padding=20)
        d = left.body
        d.setSpacing(0)
        d.addWidget(section_header("整理方式", "layers",
                                   "照片 / 视频 / 文档… 或 年 / 月 / 日"))
        d.addSpacing(14)
        self.seg_mode = Segmented([("type", "按类型"), ("date", "按日期")],
                                  value=st.get("org_mode", "type"),
                                  command=self._mode_changed)
        d.addWidget(self.seg_mode, 0, Qt.AlignmentFlag.AlignLeft)
        d.addSpacing(14)

        self.type_box = QWidget()
        tl = QVBoxLayout(self.type_box)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.setSpacing(0)
        self.sw_two_level = self._switch_row(
            tl, "保留两级目录", "照片/JPG、文档/PDF… 关闭后只分到「照片 / 文档」",
            bool(st.get("org_two_level", True)))
        d.addWidget(self.type_box)

        self.date_box = QWidget()
        dl = QVBoxLayout(self.date_box)
        dl.setContentsMargins(0, 0, 0, 0)
        dl.setSpacing(0)
        dl.addWidget(make_label("日期粒度", "fieldLabel"))
        dl.addSpacing(6)
        self.seg_gran = Segmented(
            [("year", "年"), ("month", "年-月"), ("day", "年-月-日")],
            value=st.get("org_granularity", "month"), compact=True)
        dl.addWidget(self.seg_gran, 0, Qt.AlignmentFlag.AlignLeft)
        dl.addSpacing(12)
        self.sw_exif = self._switch_row(
            dl, "优先拍摄日期", "读取照片 EXIF，失败时用修改日期",
            bool(st.get("org_exif", True)))
        d.addWidget(self.date_box)

        # ---- 右：执行方式
        right = Card(padding=20)
        o = right.body
        o.setSpacing(0)
        o.addWidget(section_header("执行方式", "settings",
                                   "建议先用「预览」确认目标位置"))
        o.addSpacing(14)
        self.seg_action = Segmented([("move", "移动"), ("copy", "复制")],
                                    value=st.get("org_action", "move"))
        o.addWidget(self.seg_action, 0, Qt.AlignmentFlag.AlignLeft)
        o.addSpacing(12)
        self.sw_recursive = self._switch_row(
            o, "包含子文件夹", "关闭后只整理当前目录",
            bool(st.get("org_recursive", True)))
        o.addSpacing(8)
        self.sw_cleanup = self._switch_row(
            o, "删除空文件夹", "移动完成后清理变空的旧目录", True)
        o.addSpacing(12)
        o.addWidget(make_divider())
        o.addSpacing(10)
        o.addWidget(make_label("每次整理都会生成操作记录，\n可点右上角「撤销上次整理」还原。",
                               "muted"))

        options.addWidget(left, 1)
        options.addWidget(right, 1)

        # ---- 预览
        prev_head = QHBoxLayout()
        prev_head.addWidget(make_label("整理预览", "h2"))
        prev_head.addStretch(1)
        self.preview_meta = make_label("还没有生成计划", "muted")
        prev_head.addWidget(self.preview_meta)
        body.addLayout(prev_head)
        self.preview_card = Card(padding=16)
        self.preview_box = self.preview_card.body
        self.preview_box.setSpacing(0)
        body.addWidget(self.preview_card)
        body.addStretch(1)
        self._placeholder_preview("选好文件夹后点右下角「预览整理」，\n"
                                  "这里会列出每个文件将去的位置。")

        # ---- 底栏
        bar, lay = footer_bar(self)
        lay.addWidget(IconLabel("shield", "green", 15))
        lay.addWidget(make_label("预览只读；执行前会再次确认", "dim"))
        lay.addStretch(1)
        self.btn_preview = Button("预览整理", "secondary", icon="layers",
                                  height=44, icon_size=16, command=self.preview)
        self.btn_preview.setFixedWidth(132)
        self.btn_run = Button("执行整理", "primary", icon="check", height=44,
                              icon_size=16, command=self.execute)
        self.btn_run.setFixedWidth(140)
        self.btn_run.setEnabled(False)
        lay.addWidget(self.btn_preview)
        lay.addWidget(self.btn_run)
        outer.addWidget(bar)

        self._mode_changed(self.seg_mode.value())

    def _switch_row(self, layout, title, desc, value) -> ToggleSwitch:
        box = QWidget()
        row = QHBoxLayout(box)
        row.setContentsMargins(0, 4, 0, 4)
        row.setSpacing(10)
        col = QVBoxLayout()
        col.setSpacing(2)
        col.addWidget(make_label(title, "body"))
        col.addWidget(make_label(desc, "muted"))
        row.addLayout(col, 1)
        sw = ToggleSwitch(checked=value)
        row.addWidget(sw, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(box)
        return sw

    def _mode_changed(self, value) -> None:
        if value == "date":
            self.type_box.setVisible(False)
            self.date_box.setVisible(True)
        else:
            self.date_box.setVisible(False)
            self.type_box.setVisible(True)

    # ------------------------------------------------------------ 设置 / 路径
    def _save_settings(self) -> None:
        self.settings.update({
            "org_dir": self.path_card.text().strip(),
            "org_mode": self.seg_mode.value(),
            "org_granularity": self.seg_gran.value(),
            "org_exif": bool(self.sw_exif.isChecked()),
            "org_recursive": bool(self.sw_recursive.isChecked()),
            "org_two_level": bool(self.sw_two_level.isChecked()),
            "org_action": self.seg_action.value(),
        })
        self.settings.save()

    def _browse(self) -> None:
        current = self.path_card.text().strip().strip('"')
        initial = current if current and os.path.isdir(current) else str(Path.home())
        chosen = QFileDialog.getExistingDirectory(self, "选择要整理的文件夹", initial)
        if chosen:
            self.path_card.set_text(os.path.normpath(chosen))

    # ------------------------------------------------------------ 预览渲染
    def _clear_preview(self) -> None:
        while self.preview_box.count():
            item = self.preview_box.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
            elif item.layout() is not None:
                self._clear_layout(item.layout())

    @staticmethod
    def _clear_layout(layout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
            elif item.layout() is not None:
                OrganizePage._clear_layout(item.layout())

    def _placeholder_preview(self, text: str) -> None:
        self._clear_preview()
        lab = make_label(text, "muted", wrap=True)
        self.preview_box.addSpacing(14)
        self.preview_box.addWidget(lab)
        self.preview_box.addSpacing(14)

    def _preview_row(self, name: str, target: str, note: str = "") -> None:
        row = QWidget()
        lay = QHBoxLayout(row)
        lay.setContentsMargins(0, 3, 0, 3)
        lay.setSpacing(8)
        left = make_label(name, "body")
        left.setMinimumWidth(160)
        lay.addWidget(left, 1)
        lay.addWidget(IconLabel("arrow-right", "faint", 13))
        right = make_label(target, "dim")
        lay.addWidget(right, 1)
        if note:
            lay.addWidget(make_label(note, "muted"))
        self.preview_box.addWidget(row)

    # ------------------------------------------------------------ 预览
    def preview(self) -> None:
        if self.busy:
            return
        raw = os.path.expandvars(os.path.expanduser(
            self.path_card.text().strip().strip('"')))
        if not raw:
            dialogs.alert(self.win, "还没有选择文件夹", "请先选择一个要整理的目录。",
                          icon="folder")
            return
        root = Path(raw)
        if not root.is_dir():
            dialogs.alert(self.win, "目录不存在", f"找不到这个文件夹：\n{root}",
                          icon="warning")
            return
        self._save_settings()
        self.root = root
        self.busy = True
        self.btn_preview.setEnabled(False)
        self.btn_preview.setText("正在预览…")
        self.btn_run.setEnabled(False)
        self.win.set_status("正在生成整理计划…", "amber", "只读预览 · 不会移动文件")
        self.win.log(f"生成整理计划：{root}", "info")
        mode = self.seg_mode.value()
        gran = self.seg_gran.value()
        exif = bool(self.sw_exif.isChecked())
        recursive = bool(self.sw_recursive.isChecked())
        two = bool(self.sw_two_level.isChecked())

        def work(_h):
            rows, summary, skipped = org_svc.build_plan(
                root, mode=mode, granularity=gran, use_exif=exif,
                recursive=recursive, two_level=two)
            return rows, summary, skipped

        def done(payload):
            self.on_plan(*payload)

        def fail(exc, _tb):
            self.on_plan([], {}, 0, str(exc))

        self.win.runner.submit(work, on_ok=done, on_err=fail, name="org-plan")

    def on_plan(self, rows, summary, skipped, error="") -> None:
        self.busy = False
        self.btn_preview.setEnabled(True)
        self.btn_preview.setText("预览整理")
        self.win.set_status("引擎就绪", "green")
        if error:
            self.win.log(f"整理计划失败：{error}", "err")
            self.win.toast("整理计划生成失败", "err")
            self._placeholder_preview(f"生成计划失败：{error}")
            self.preview_meta.setText("失败")
            self.btn_run.setEnabled(False)
            return
        self.plan_rows = rows
        self.summary = summary
        self._clear_preview()
        if not rows:
            self.preview_meta.setText("没有需要整理的文件")
            self._placeholder_preview(
                "没有需要整理的文件。\n"
                "如果文件已经在目标结构里，会自动跳过。")
            self.btn_run.setEnabled(False)
            self.win.toast("没有需要整理的文件", "info")
            return
        total_size = sum(v[1] for v in summary.values())
        self.preview_meta.setText(
            f"{len(rows):,} 个文件 · {len(summary)} 个目标文件夹 · "
            f"{core.human_size(total_size)}")
        chips_row = QHBoxLayout()
        chips_row.setSpacing(6)
        for label, (n, size) in sorted(summary.items(),
                                       key=lambda kv: -kv[1][0])[:6]:
            chips_row.addWidget(Chip(f"{label} {n}", color="accent",
                                     bg="accent_dim", height=26, font_size=12))
        if len(summary) > 6:
            chips_row.addWidget(make_label(f"+{len(summary) - 6} 类", "muted"))
        chips_row.addStretch(1)
        self.preview_box.addLayout(chips_row)
        self.preview_box.addSpacing(8)
        shown = rows[:250]
        for label, src, dst_dir, name in shown:
            try:
                rel = os.path.relpath(dst_dir, str(self.root))
            except Exception:
                rel = dst_dir
            self._preview_row(name, rel, "")
        if len(rows) > len(shown):
            self.preview_box.addSpacing(6)
            self.preview_box.addWidget(make_label(
                f"还有 {len(rows) - len(shown):,} 个文件未显示", "muted"))
        skipped_note = f"，已跳过 {skipped} 个已在目标位置的文件" if skipped else ""
        self.win.log(f"整理计划：{len(rows)} 个文件，{len(summary)} 个目标目录"
                     f"{skipped_note}", "ok")
        self.btn_run.setEnabled(True)

    # ------------------------------------------------------------ 执行
    def execute(self) -> None:
        if self.busy:
            return
        if not self.plan_rows:
            self.win.toast("请先点「预览整理」", "warn")
            return
        action = self.seg_action.value()
        action_cn = "移动" if action == "move" else "复制"
        msg = (f"将{action_cn} {len(self.plan_rows):,} 个文件到分类子文件夹。\n\n"
               f"目标位置：{short_root(str(self.root))}\n"
               f"{'原文件会保留。' if action == 'copy' else '移动后可点「撤销上次整理」还原。'}")
        if dialogs.confirm(self.win, f"确认{action_cn}文件", msg,
                           ok_text="开始整理", cancel_text="再看看",
                           icon="warning") != "ok":
            return
        self._save_settings()
        rows = list(self.plan_rows)
        root = self.root
        cleanup = bool(self.sw_cleanup.isChecked()) and action == "move"
        self.busy = True
        self.btn_run.setEnabled(False)
        self.btn_preview.setEnabled(False)
        self.btn_run.setText("正在整理…")
        self.win.set_status("正在整理文件…", "amber", f"{action_cn}中 · 请稍候")
        self.win.log(f"开始整理：{len(rows)} 个文件（{action_cn}）", "info")

        def work(handle):
            def prog(done, total, name):
                handle.report((done, total, name))

            done, failed, manifest, removed = org_svc.apply_plan(
                rows, action=action, cleanup_empty=cleanup, root=root,
                on_progress=prog, cancel=handle.cancel)
            return done, failed, manifest, removed, action_cn, len(rows)

        def progress(payload):
            done, total, name = payload
            if done % 200 == 0 or done == total:
                self.win.log(f"整理进度 {done:,}/{total:,} · {name}", "info")

        def done(payload):
            self.on_done(*payload)

        def fail(exc, _tb):
            self.win.log(f"整理失败：{exc}", "err")
            self.on_done(0, len(rows), "", 0, action_cn, len(rows))

        self.win.runner.submit(work, on_ok=done, on_err=fail,
                               on_progress=progress, name="org-apply")

    def on_done(self, done, failed, manifest, removed, action_cn, total) -> None:
        self.busy = False
        self.plan_rows = []
        self.btn_run.setText("执行整理")
        self.btn_run.setEnabled(False)
        self.btn_preview.setEnabled(True)
        self.win.set_status("引擎就绪", "green")
        self.undo_btn.setEnabled(org_svc.last_manifest() is not None)
        if failed:
            self.win.log(f"整理完成：成功 {done} 个，失败 {failed} 个", "warn")
            self.win.toast(f"完成 {done} 个，{failed} 个失败", "warn")
        else:
            self.win.log(f"整理完成：{done} 个文件已{action_cn}，"
                         f"清理空文件夹 {removed} 个", "ok")
            self.win.toast(f"已{action_cn} {done} 个文件", "ok")
        self.preview_meta.setText("整理完成")
        self._placeholder_preview(
            f"本次已{action_cn} {done} 个文件"
            + (f"，失败 {failed} 个（详见运行日志）" if failed else "")
            + (f"，清理空文件夹 {removed} 个" if removed else "")
            + "。\n点右下角「预览整理」可以整理下一批。")

    # ------------------------------------------------------------ 撤销
    def undo(self) -> None:
        if self.busy:
            return
        mp = org_svc.last_manifest()
        if not mp:
            self.win.toast("没有可以撤销的整理/移动记录", "info")
            return
        try:
            data = org_svc.read_manifest(mp)
        except Exception:
            dialogs.alert(self.win, "操作记录损坏", "无法读取上一次整理记录。",
                          icon="warning")
            return
        if not isinstance(data, dict):
            dialogs.alert(self.win, "操作记录损坏", "无法读取上一次整理记录。",
                          icon="warning")
            return
        kind_label = "移动" if data.get("kind") == "finder" else "整理"
        msg = (f"将撤销 {data.get('time', '未知时间')} 的{kind_label}"
               f"（{data.get('count', '?')} 个文件）：\n"
               f"把文件放回原来的位置。\n\n如果原位置已有同名文件，会跳过。")
        if dialogs.confirm(self.win, f"撤销上次{kind_label}", msg, ok_text="撤销",
                           cancel_text="取消", icon="warning") != "ok":
            return
        self.busy = True
        self.undo_btn.setEnabled(False)
        self.btn_preview.setEnabled(False)
        self.btn_run.setEnabled(False)
        self.win.set_status(f"正在撤销{kind_label}…", "amber", "把文件放回原位")
        self.win.log(f"撤销{kind_label}：{Path(mp).name}", "info")

        def work(_h):
            return org_svc.undo(mp)

        def done(payload):
            self.on_undo_done(*payload)

        def fail(exc, _tb):
            self.win.log(f"撤销失败：{exc}", "err")
            self.on_undo_done(0, -1)

        self.win.runner.submit(work, on_ok=done, on_err=fail, name="org-undo")

    def on_undo_done(self, done, failed) -> None:
        self.busy = False
        self.btn_preview.setEnabled(True)
        self.btn_run.setEnabled(False)
        self.undo_btn.setEnabled(org_svc.last_manifest() is not None)
        self.win.set_status("引擎就绪", "green")
        if failed < 0:
            self.win.toast("撤销失败，请查看日志", "err")
            return
        self.win.log(f"撤销完成：{done} 个文件已放回原位"
                     + (f"，{failed} 个失败" if failed else ""),
                     "warn" if failed else "ok")
        self.win.toast(f"已撤销 {done} 个文件", "ok" if not failed else "warn")
        self.preview_meta.setText("已撤销")
        self._placeholder_preview("已撤销上一次整理/移动，文件已放回原位。")

    def on_show(self) -> None:
        self.undo_btn.setEnabled(org_svc.last_manifest() is not None)
        if not self.path_card.text():
            self.path_card.set_text(self.settings.get("last_dir", ""))
