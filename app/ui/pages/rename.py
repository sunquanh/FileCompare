"""批量重命名页：查找替换、前后缀、序号模板、大小写，实时预览后执行/撤销。"""
from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QLineEdit, QVBoxLayout,
                               QWidget)

from ...services import rename as ren_svc
from .. import dialogs
from ..widgets import (Button, Card, IconLabel, PathCard, Segmented,
                       ToggleSwitch, make_label, section_header, _repolish)
from .base import Page, ScrollBody, footer_bar, make_header


def _edit(placeholder: str = "", text: str = "", width: int | None = None) -> QLineEdit:
    edit = QLineEdit(str(text or ""))
    edit.setPlaceholderText(placeholder)
    edit.setMinimumHeight(34)
    if width:
        edit.setFixedWidth(width)
    return edit


class RenamePage(Page):
    def __init__(self, win, parent=None):
        super().__init__(win, parent)
        self.rows = []
        self.busy = False
        self._plan_gen = 0
        self._pending = QTimer(self)
        self._pending.setSingleShot(True)
        self._pending.setInterval(350)
        self._pending.timeout.connect(self._refresh)
        self._build()
        self._sync_rule_states()

    # ------------------------------------------------------------ 构建
    def _build(self) -> None:
        st = self.settings
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.scroll = ScrollBody(self, margins=(32, 24, 32, 20), spacing=14)
        outer.addWidget(self.scroll, 1)
        body = self.scroll.body

        self.undo_btn = Button("撤销上次改名", "ghost", icon="history",
                               height=38, icon_size=16, command=self.undo)
        body.addWidget(make_header(
            "批量重命名", "查找替换、加前后缀、序号模板，先预览再执行。",
            right=self.undo_btn))

        self.path_card = PathCard(
            "要重命名的文件夹", "只改文件名，不动文件内容",
            button_text="选择文件夹", icon="folder")
        self.path_card.set_text(st.get("ren_dir") or st.get("last_dir", ""))
        self.path_card.submitted.connect(self._changed)
        self.path_card.browse_clicked.connect(self._browse)
        body.addWidget(self.path_card)

        card = Card(padding=20)
        c = card.body
        c.setSpacing(0)
        c.addWidget(section_header("重命名规则", "edit",
                                   "多个规则会按顺序叠加，扩展名始终保留"))
        c.addSpacing(12)

        # 范围
        scope_row = QHBoxLayout()
        scope_row.setSpacing(10)
        col = QVBoxLayout()
        col.setSpacing(2)
        col.addWidget(make_label("包含子文件夹", "body"))
        col.addWidget(make_label("关闭后只列出当前目录的文件", "muted"))
        scope_row.addLayout(col, 1)
        self.sw_recursive = ToggleSwitch(checked=bool(st.get("ren_recursive")),
                                         command=lambda _v: self._changed())
        scope_row.addWidget(self.sw_recursive, 0, Qt.AlignmentFlag.AlignVCenter)
        c.addLayout(scope_row)
        c.addSpacing(12)

        # 查找替换
        rep_row = QHBoxLayout()
        rep_row.setSpacing(6)
        self.sw_replace = ToggleSwitch(
            checked=bool(st.get("ren_use_replace")),
            command=lambda _v: (self._changed(), self._sync_rule_states()))
        rep_row.addWidget(self.sw_replace)
        self.lbl_replace = make_label("查找替换", "body")
        self.lbl_replace.setFixedWidth(62)
        rep_row.addWidget(self.lbl_replace)
        self.find_edit = _edit("要查找的文字", st.get("ren_find", ""))
        self.find_edit.setMinimumWidth(90)
        rep_row.addWidget(self.find_edit, 1)
        self.lbl_arrow = make_label("→", "muted")
        rep_row.addWidget(self.lbl_arrow)
        self.replace_edit = _edit("替换为", st.get("ren_replace", ""))
        self.replace_edit.setMinimumWidth(90)
        rep_row.addWidget(self.replace_edit, 1)
        self.lbl_icase = make_label("忽略大小写", "muted")
        rep_row.addSpacing(4)
        rep_row.addWidget(self.lbl_icase)
        self.sw_icase = ToggleSwitch(checked=bool(st.get("ren_icase")),
                                     command=lambda _v: self._changed())
        rep_row.addWidget(self.sw_icase)
        c.addLayout(rep_row)
        c.addSpacing(10)

        # 前后缀
        affix_row = QHBoxLayout()
        affix_row.setSpacing(6)
        lbl = make_label("添加前后缀", "body")
        lbl.setFixedWidth(72)
        affix_row.addWidget(lbl)
        self.prefix_edit = _edit("前缀，如 2025_", st.get("ren_prefix", ""))
        affix_row.addWidget(self.prefix_edit, 1)
        self.suffix_edit = _edit("后缀，如 _已整理", st.get("ren_suffix", ""))
        affix_row.addWidget(self.suffix_edit, 1)
        c.addLayout(affix_row)
        c.addSpacing(10)

        # 模板 + 序号
        tpl_row = QHBoxLayout()
        tpl_row.setSpacing(6)
        self.sw_template = ToggleSwitch(
            checked=bool(st.get("ren_use_template")),
            command=lambda _v: (self._changed(), self._sync_rule_states()))
        tpl_row.addWidget(self.sw_template)
        self.lbl_template = make_label("命名模板", "body")
        self.lbl_template.setFixedWidth(62)
        tpl_row.addWidget(self.lbl_template)
        self.template_edit = _edit("例如 旅行_{n} 或 {日期}_{原名}",
                                   st.get("ren_template", "{原名}_{n}"))
        tpl_row.addWidget(self.template_edit, 1)
        self.lbl_start = make_label("起始", "muted")
        tpl_row.addSpacing(4)
        tpl_row.addWidget(self.lbl_start)
        self.start_edit = _edit("", str(st.get("ren_start", "1")), 46)
        tpl_row.addWidget(self.start_edit)
        self.lbl_width = make_label("位数", "muted")
        tpl_row.addSpacing(4)
        tpl_row.addWidget(self.lbl_width)
        self.seg_width = Segmented([(1, "1"), (2, "2"), (3, "3")],
                                   value=int(st.get("ren_width", 2)),
                                   compact=True,
                                   command=lambda _v: self._changed())
        tpl_row.addWidget(self.seg_width)
        c.addLayout(tpl_row)
        c.addSpacing(6)
        c.addWidget(make_label("可用变量：{原名} 原主名 · {n} 序号 · {日期} 修改日期",
                               "faint"))
        c.addSpacing(12)

        # 大小写
        case_row = QHBoxLayout()
        case_row.setSpacing(12)
        case_row.addWidget(make_label("英文大小写", "body"))
        self.seg_case = Segmented(
            [("none", "保持不变"), ("upper", "全部大写"),
             ("lower", "全部小写"), ("title", "首字母大写")],
            value=st.get("ren_case", "none"), compact=True,
            command=lambda _v: self._changed())
        case_row.addWidget(self.seg_case)
        case_row.addStretch(1)
        c.addLayout(case_row)
        body.addWidget(card)

        # 预览
        prev_head = QHBoxLayout()
        prev_head.addWidget(make_label("重命名预览", "h2"))
        prev_head.addStretch(1)
        self.preview_meta = make_label("请选择文件夹", "muted")
        prev_head.addWidget(self.preview_meta)
        body.addLayout(prev_head)
        self.preview_card = Card(padding=16)
        self.preview_box = self.preview_card.body
        self.preview_box.setSpacing(0)
        body.addWidget(self.preview_card)
        body.addStretch(1)
        self._placeholder_preview("选择文件夹并设置规则后，这里会实时显示 "
                                  "「旧文件名 → 新文件名」。")

        # 底栏
        bar, lay = footer_bar(self)
        lay.addWidget(IconLabel("warning", "amber", 15))
        lay.addWidget(make_label("改名有风险，执行前请先确认预览", "dim"))
        lay.addStretch(1)
        self.btn_run = Button("执行重命名", "primary", icon="edit", height=44,
                              icon_size=16, command=self.execute)
        self.btn_run.setFixedWidth(150)
        self.btn_run.setEnabled(False)
        lay.addWidget(self.btn_run)
        outer.addWidget(bar)

        for edit in (self.find_edit, self.replace_edit, self.prefix_edit,
                     self.suffix_edit, self.template_edit, self.start_edit):
            edit.textChanged.connect(lambda _t: self._changed())
        self.path_card.edit.textChanged.connect(lambda _t: self._changed())

    # ------------------------------------------------------------ 取值
    def _rename_options(self):
        try:
            start = int(self.start_edit.text().strip() or "1")
        except ValueError:
            start = 1
        return ren_svc.make_options(
            find=self.find_edit.text(),
            replace=self.replace_edit.text(),
            use_replace=bool(self.sw_replace.isChecked()),
            case_insensitive=bool(self.sw_icase.isChecked()),
            prefix=self.prefix_edit.text(),
            suffix=self.suffix_edit.text(),
            use_template=bool(self.sw_template.isChecked()),
            template=self.template_edit.text() or "{原名}",
            start=start,
            width=int(self.seg_width.value()),
            letter_case=self.seg_case.value(),
            recursive=bool(self.sw_recursive.isChecked()),
        )

    def _browse(self) -> None:
        current = self.path_card.text().strip().strip('"')
        initial = current if current and os.path.isdir(current) else str(Path.home())
        chosen = QFileDialog.getExistingDirectory(self, "选择要重命名的文件夹", initial)
        if chosen:
            self.path_card.set_text(os.path.normpath(chosen))
            self._changed()

    def _save_settings(self) -> None:
        self.settings.update({
            "ren_dir": self.path_card.text().strip(),
            "ren_recursive": bool(self.sw_recursive.isChecked()),
            "ren_find": self.find_edit.text(),
            "ren_replace": self.replace_edit.text(),
            "ren_use_replace": bool(self.sw_replace.isChecked()),
            "ren_icase": bool(self.sw_icase.isChecked()),
            "ren_prefix": self.prefix_edit.text(),
            "ren_suffix": self.suffix_edit.text(),
            "ren_use_template": bool(self.sw_template.isChecked()),
            "ren_template": self.template_edit.text(),
            "ren_start": self.start_edit.text(),
            "ren_width": int(self.seg_width.value()),
            "ren_case": self.seg_case.value(),
        })
        self.settings.save()

    # ------------------------------------------------------------ 预览
    def _clear_preview(self) -> None:
        while self.preview_box.count():
            item = self.preview_box.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()

    def _placeholder_preview(self, text: str) -> None:
        self._clear_preview()
        self.preview_box.addSpacing(14)
        self.preview_box.addWidget(make_label(text, "muted", wrap=True))
        self.preview_box.addSpacing(14)

    def _preview_row(self, old: str, new: str, tone: str = "normal",
                     note: str = "") -> None:
        row = QWidget()
        lay = QHBoxLayout(row)
        lay.setContentsMargins(0, 3, 0, 3)
        lay.setSpacing(8)
        left = make_label(old, "body")
        left.setMinimumWidth(160)
        lay.addWidget(left, 1)
        lay.addWidget(IconLabel("arrow-right", "faint", 13))
        right = make_label(new, "h3")
        if tone == "warn":
            right.setProperty("tone", "amber")
        lay.addWidget(right, 1)
        if note:
            lay.addWidget(make_label(note, "muted"))
        self.preview_box.addWidget(row)

    def _changed(self, *_args) -> None:
        self._pending.start()

    def _sync_rule_states(self) -> None:
        on = bool(self.sw_replace.isChecked())
        self.find_edit.setEnabled(on)
        self.replace_edit.setEnabled(on)
        self.sw_icase.setEnabled(on)
        for lab, active_tone in ((self.lbl_replace, "body"),
                                 (self.lbl_icase, "muted"),
                                 (self.lbl_arrow, "muted")):
            lab.setProperty("tone", active_tone if on else "faint")
            _repolish(lab)
        on = bool(self.sw_template.isChecked())
        self.template_edit.setEnabled(on)
        self.start_edit.setEnabled(on)
        self.seg_width.set_enabled(on)
        for lab, active_tone in ((self.lbl_template, "body"),
                                 (self.lbl_start, "muted"),
                                 (self.lbl_width, "muted")):
            lab.setProperty("tone", active_tone if on else "faint")
            _repolish(lab)

    def _refresh(self) -> None:
        if self.busy:
            return
        raw = os.path.expandvars(os.path.expanduser(
            self.path_card.text().strip().strip('"')))
        if not raw or not os.path.isdir(raw):
            self.rows = []
            self.preview_meta.setText("请选择文件夹")
            self.btn_run.setEnabled(False)
            self._placeholder_preview("选择一个文件夹，规则会实时预览。")
            return
        self._plan_gen += 1
        token = self._plan_gen
        options = self._rename_options()
        self.preview_meta.setText("正在生成预览…")
        self.btn_run.setEnabled(False)

        def work(_h):
            rows, summary = ren_svc.build_plan(Path(raw), options)
            return rows, summary

        def done(payload):
            rows, summary = payload
            self.on_plan(token, rows, summary, "")

        def fail(exc, _tb):
            self.on_plan(token, [], {}, str(exc))

        self.win.runner.submit(work, on_ok=done, on_err=fail, name="ren-plan")

    def on_plan(self, token, rows, summary, error="") -> None:
        if token != self._plan_gen or self.busy:
            return
        if error:
            self.win.log(f"预览失败：{error}", "err")
            self.rows = []
            self.preview_meta.setText("预览失败")
            self.btn_run.setEnabled(False)
            self._placeholder_preview(f"读取文件夹失败：{error}")
            return
        self.rows = rows
        changes = [r for r in rows if r[3] != "same"]
        auto = sum(1 for r in rows if r[3] == "auto")
        self.preview_meta.setText(
            f"{len(rows):,} 个文件 · {len(changes):,} 个将改名"
            + (f" · {auto} 个自动编号" if auto else ""))
        self._clear_preview()
        if not changes:
            self._placeholder_preview(
                "没有文件需要改名。\n调整规则后再看看，或确认文件是否已符合命名。")
            self.btn_run.setEnabled(False)
            return
        for src, old, new, status in changes[:250]:
            self._preview_row(old, new,
                              tone="warn" if status == "auto" else "normal",
                              note="自动编号" if status == "auto" else "")
        if len(changes) > 250:
            self.preview_box.addSpacing(6)
            self.preview_box.addWidget(make_label(
                f"还有 {len(changes) - 250:,} 个文件未显示", "muted"))
        self.btn_run.setEnabled(bool(changes))

    # ------------------------------------------------------------ 执行
    def execute(self) -> None:
        if self.busy:
            return
        changes = [r for r in self.rows if r[3] != "same"]
        if not changes:
            self.win.toast("没有文件需要改名", "info")
            return
        raw = self.path_card.text().strip().strip('"')
        msg = (f"将重命名 {len(changes):,} 个文件。\n\n"
               f"示例：{changes[0][1]}  →  {changes[0][2]}\n\n"
               "重命名记录会保存，可点右上角「撤销上次改名」还原。")
        if dialogs.confirm(self.win, "确认批量重命名", msg, ok_text="开始改名",
                           cancel_text="再看看", icon="warning") != "ok":
            return
        self._save_settings()
        rows = list(self.rows)
        root = Path(raw)
        self.busy = True
        self.btn_run.setEnabled(False)
        self.btn_run.setText("正在改名…")
        self.win.set_status("正在重命名…", "amber", "请稍候")
        self.win.log(f"开始批量重命名：{len(changes)} 个文件", "info")

        def work(handle):
            def prog(done, total, name):
                handle.report((done, total, name))

            done, failed, manifest = ren_svc.apply_plan(
                rows, root=root, on_progress=prog, cancel=handle.cancel)
            return done, failed, manifest, len(changes)

        def progress(payload):
            done, total, name = payload
            if done % 200 == 0 or done == total:
                self.win.log(f"改名进度 {done:,}/{total:,} · {name}", "info")

        def done(payload):
            self.on_done(*payload)

        def fail(exc, _tb):
            self.win.log(f"重命名失败：{exc}", "err")
            self.on_done(0, len(changes), "", len(changes))

        self.win.runner.submit(work, on_ok=done, on_err=fail,
                               on_progress=progress, name="ren-apply")

    def on_done(self, done, failed, manifest, total) -> None:
        self.busy = False
        self.btn_run.setText("执行重命名")
        self.win.set_status("引擎就绪", "green")
        self.undo_btn.setEnabled(ren_svc.last_manifest() is not None)
        self.win.log(f"重命名完成：成功 {done} 个"
                     + (f"，失败 {failed} 个" if failed else ""),
                     "warn" if failed else "ok")
        self.win.toast(f"已重命名 {done} 个文件",
                       "ok" if not failed else "warn")
        self._refresh()

    def undo(self) -> None:
        if self.busy:
            return
        mp = ren_svc.last_manifest()
        if not mp:
            self.win.toast("没有可以撤销的改名记录", "info")
            return
        try:
            data = ren_svc.read_manifest(mp)
        except Exception:
            dialogs.alert(self.win, "操作记录损坏", "无法读取上一次改名记录。",
                          icon="warning")
            return
        if not isinstance(data, dict):
            dialogs.alert(self.win, "操作记录损坏", "无法读取上一次改名记录。",
                          icon="warning")
            return
        msg = (f"将撤销 {data.get('time', '未知时间')} 的改名"
               f"（{data.get('count', '?')} 个文件）：\n"
               "把文件名改回原来的样子。")
        if dialogs.confirm(self.win, "撤销上次改名", msg, ok_text="撤销",
                           cancel_text="取消", icon="warning") != "ok":
            return
        self.busy = True
        self.undo_btn.setEnabled(False)
        self.btn_run.setEnabled(False)
        self.win.set_status("正在撤销改名…", "amber", "恢复原文件名")
        self.win.log(f"撤销改名：{Path(mp).name}", "info")

        def work(_h):
            return ren_svc.undo(mp)

        def done(payload):
            self.on_undo_done(*payload)

        def fail(exc, _tb):
            self.win.log(f"撤销失败：{exc}", "err")
            self.on_undo_done(0, -1)

        self.win.runner.submit(work, on_ok=done, on_err=fail, name="ren-undo")

    def on_undo_done(self, done, failed) -> None:
        self.busy = False
        self.undo_btn.setEnabled(ren_svc.last_manifest() is not None)
        self.win.set_status("引擎就绪", "green")
        if failed < 0:
            self.win.toast("撤销失败，请查看日志", "err")
            return
        self.win.log(f"撤销改名完成：{done} 个文件"
                     + (f"，{failed} 个失败" if failed else ""),
                     "warn" if failed else "ok")
        self.win.toast(f"已撤销 {done} 个文件", "ok" if not failed else "warn")
        self._refresh()

    def on_show(self) -> None:
        self.undo_btn.setEnabled(ren_svc.last_manifest() is not None)
        if not self.path_card.text():
            self.path_card.set_text(self.settings.get("last_dir", ""))
        self._changed()
