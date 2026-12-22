"""扫描页：选文件夹、勾检测内容、调扫描选项，然后开始扫描。"""
from __future__ import annotations

import os
from pathlib import Path

import dedup_core as core
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                               QLineEdit, QMenu, QSizePolicy, QVBoxLayout,
                               QWidget)

from ...core import settings as settings_mod
from ...services import scan as scan_svc
from .. import dialogs, theme
from ..widgets import (Button, Card, Chip, IconBubble, IconLabel, PathCard,
                       Segmented, ToggleSwitch, make_divider, make_label,
                       section_header)
from .base import Page, ScrollBody, footer_bar, make_header

_STRICT_HINTS = {
    "relaxed": "宽松：更容易找到相似文件，可能混入少量误判",
    "standard": "标准：在漏检和误判之间取平衡（推荐）",
    "strict": "严格：只保留高度相似的结果，更保守",
}


def _edit(placeholder: str = "", text: str = "", height: int = 34) -> QLineEdit:
    edit = QLineEdit(str(text or ""))
    edit.setPlaceholderText(placeholder)
    edit.setMinimumHeight(height)
    return edit


class ScanPage(Page):
    def __init__(self, win, parent=None):
        super().__init__(win, parent)
        self._tips_wanted = True
        self._tips_shown = True
        self._validate_timer = QTimer(self)
        self._validate_timer.setSingleShot(True)
        self._validate_timer.setInterval(220)
        self._validate_timer.timeout.connect(self._validate_path)
        self._build()
        self._on_resize()

    # ------------------------------------------------------------ 构建
    def _build(self) -> None:
        st = self.settings
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.scroll = ScrollBody(self, margins=(32, 24, 32, 16), spacing=14)
        outer.addWidget(self.scroll, 1)
        body = self.scroll.body

        chip = Chip("本机离线处理", icon="shield", color="green", bg="green_dim")
        body.addWidget(make_header(
            "扫描文件夹", "在本地比对文件内容。先看清楚，再决定清理哪些。",
            right=chip))

        # 目录
        self.path_card = PathCard(
            "扫描目录", "可直接输入或粘贴路径，也可以把文件夹拖到卡片上",
            button_text="选择文件夹", icon="folder",
            placeholder=r"例如：D:\照片")
        self.path_card.set_text(st.get("last_dir", ""))
        self.path_card.edit.returnPressed.connect(self.start_scan)
        self.path_card.edit.textChanged.connect(self._path_edited)
        self.path_card.browse_clicked.connect(self.browse)
        self.path_card.dropped.connect(self._on_dropped)
        body.addWidget(self.path_card)

        # 选项区：左右两栏
        options = QHBoxLayout()
        options.setSpacing(16)
        body.addLayout(options)

        # ---- 左：检测内容
        detect = Card(padding=20)
        d = detect.body
        d.setSpacing(0)
        d.addWidget(section_header("检测内容", "layers", "勾选需要查找的重复类型"))
        d.addSpacing(8)
        self.sw_exact = self._detect_row(
            d, "完全重复", "字节完全一致的文件，零误判", "document",
            "accent", "accent_dim", bool(st.get("exact", True)))
        self.sw_photo = self._detect_row(
            d, "相似照片", "同一张图的不同尺寸、压缩或格式版本", "image",
            "amber", "amber_dim", bool(st.get("photos", True)))
        self.sw_video = self._detect_row(
            d, "重复视频", "时长与关键帧接近的视频，速度较慢", "video",
            "violet", "violet_dim", bool(st.get("videos", True)))
        video_ok = True
        try:
            video_ok = bool(core.video_available())
        except Exception:
            video_ok = False
        if not video_ok:
            self.sw_video.set_value(False)
            self.sw_video.setEnabled(False)
        self.sw_audio = self._detect_row(
            d, "重复音乐", "歌手 + 标题 + 时长相同，支持 MP3 / FLAC / M4A", "audio",
            "teal", "teal_dim", bool(st.get("audio", True)))
        self.sw_name = self._detect_row(
            d, "同名相似", "去掉「副本 / Copy(2)」标记后同名，可能是旧版本", "copy",
            "pink", "pink_dim", bool(st.get("names", True)))
        self.sw_fuzzy = self._detect_row(
            d, "文件名模糊匹配", "名称相近且大小接近，适合找同一文档的多个版本",
            "filter", "pink", "pink_dim", bool(st.get("names_fuzzy", False)))

        d.addSpacing(12)
        d.addWidget(make_divider())
        d.addSpacing(10)
        for text in self._detect_notes():
            row = QHBoxLayout()
            row.setSpacing(6)
            row.addWidget(IconLabel("info", "muted", 14),
                          alignment=Qt.AlignmentFlag.AlignTop)
            lab = make_label(text, "muted", wrap=True)
            row.addWidget(lab, 1)
            d.addLayout(row)
            d.addSpacing(4)
        d.addStretch(1)

        # ---- 右：扫描选项
        opt = Card(padding=20)
        o = opt.body
        o.setSpacing(0)
        head_row = QHBoxLayout()
        head_row.setSpacing(6)
        head_row.addWidget(section_header("扫描选项", "settings"))
        head_row.addStretch(1)
        self.btn_preset = Button("方案", "secondary", icon="folder-open",
                                 height=28, icon_size=13,
                                 command=self._preset_menu)
        head_row.addWidget(self.btn_preset, 0, Qt.AlignmentFlag.AlignTop)
        o.addLayout(head_row)

        o.addSpacing(8)
        o.addWidget(make_label("识别严格程度", "fieldLabel"))
        o.addSpacing(4)
        self.seg_strict = Segmented(
            [("relaxed", "宽松"), ("standard", "标准"), ("strict", "严格")],
            value=st.get("strictness", "standard"))
        self.seg_strict.changed.connect(self._strict_changed)
        o.addWidget(self.seg_strict, 0, Qt.AlignmentFlag.AlignLeft)
        self.strict_hint = make_label("", "faint")
        o.addSpacing(3)
        o.addWidget(self.strict_hint)

        o.addSpacing(10)
        o.addWidget(make_label("最小文件大小", "fieldLabel"))
        o.addSpacing(4)
        self.seg_size = Segmented(
            [(0, "不限"), (1 << 20, "1 MB"), (10 << 20, "10 MB"),
             (100 << 20, "100 MB")],
            value=int(st.get("min_size", 0)), compact=True)
        o.addWidget(self.seg_size, 0, Qt.AlignmentFlag.AlignLeft)

        o.addSpacing(10)
        self.sw_recursive = self._switch_row(
            o, "包含子文件夹", "关闭后只扫描当前目录",
            bool(st.get("recursive", True)))
        o.addSpacing(4)
        cache_row = QHBoxLayout()
        cache_row.setSpacing(6)
        self.sw_cache = self._switch_row(
            cache_row, "指纹缓存", "重复扫描同一批文件时更快",
            bool(st.get("cache", True)))
        self.btn_clear_cache = Button("清理缓存", "ghost", height=28,
                                      icon_size=13, command=self.clear_cache)
        cache_row.addWidget(self.btn_clear_cache)
        o.addLayout(cache_row)
        o.addSpacing(4)
        self.sw_quick = self._switch_row(
            o, "快速扫描", "只找完全重复，跳过照片/视频/音乐/同名",
            bool(st.get("quick_scan", False)))

        # ---- 高级选项（默认折叠，避免一屏文字和输入框）
        o.addSpacing(8)
        adv_head = QHBoxLayout()
        adv_head.setSpacing(8)
        self.btn_adv = Button("高级选项", "ghost", icon="chevron-down",
                              height=28, icon_size=13, command=self._toggle_adv)
        adv_head.addWidget(self.btn_adv)
        self.adv_summary = make_label("", "faint")
        adv_head.addWidget(self.adv_summary)
        adv_head.addStretch(1)
        o.addLayout(adv_head)

        self.adv_body = QWidget()
        adv = QVBoxLayout(self.adv_body)
        adv.setContentsMargins(0, 0, 0, 0)
        adv.setSpacing(0)
        adv.addSpacing(4)
        adv.addWidget(make_divider())
        adv.addSpacing(10)

        adv.addWidget(make_label("自定义阈值（留空用预设）", "fieldLabel"))
        adv.addSpacing(4)
        th = QHBoxLayout()
        th.setSpacing(6)
        th.addWidget(make_label("结构相关 ≥", "muted"))
        self.ncc_edit = _edit("如 0.95", st.get("img_ncc", ""), 30)
        self.ncc_edit.setFixedWidth(74)
        th.addWidget(self.ncc_edit)
        th.addSpacing(8)
        th.addWidget(make_label("布局差 ≤", "muted"))
        self.layout_edit = _edit("如 12", st.get("img_layout", ""), 30)
        self.layout_edit.setFixedWidth(74)
        th.addWidget(self.layout_edit)
        th.addStretch(1)
        adv.addLayout(th)

        adv.addSpacing(8)
        self.exclude_edit = self._labeled_edit(
            adv, "排除目录", "例如：缓存, 备份（逗号分隔）", st.get("exclude", ""))
        self.ignore_edit = self._labeled_edit(
            adv, "忽略文件/目录（扫描时跳过，完整路径，逗号分隔）",
            r"例如：D:\旧照片\a.jpg, D:\备份（多个用逗号分隔）",
            st.get("ignore_paths", ""))
        self.protect_edit = self._labeled_edit(
            adv, "保护文件夹（永不清理）",
            r"例如：D:\照片原图（多个用逗号分隔）", st.get("protect", ""))
        adv.addWidget(make_label("保护文件夹里的文件会标记为「保护」，不会被勾选或删除",
                                 "faint", wrap=True))
        self.reference_edit = self._labeled_edit(
            adv, "参考目录（只比对、不清理，可放在扫描目录之外）",
            r"例如：D:\照片原图（多个用逗号分隔）", st.get("reference", ""))
        self.adv_body.setVisible(False)
        o.addWidget(self.adv_body)
        for edit in (self.ncc_edit, self.layout_edit, self.exclude_edit,
                     self.ignore_edit, self.protect_edit, self.reference_edit):
            edit.textChanged.connect(self._update_adv_summary)
        o.addStretch(1)

        options.addWidget(detect, 1)
        options.addWidget(opt, 1)

        # 流程提示（窗口太矮时自动隐藏）
        self.tips_card = Card(padding=16)
        tips = QHBoxLayout()
        tips.setContentsMargins(0, 0, 0, 0)
        tips.setSpacing(18)
        for icon, color, dim, title, desc in (
                ("layers", "accent", "accent_dim", "分组浏览",
                 "内容相同或相似的文件聚成一组"),
                ("check", "green", "green_dim", "勾选清理",
                 "想删的点一下，每组至少留一个"),
                ("shield", "amber", "amber_dim", "可还原",
                 "清理进回收站，误删也能找回")):
            item = QWidget()
            row = QHBoxLayout(item)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(9)
            row.addWidget(IconBubble(icon, color, dim, 32, 16))
            col = QVBoxLayout()
            col.setSpacing(2)
            col.addWidget(make_label(title, "h3"))
            col.addWidget(make_label(desc, "muted"))
            row.addLayout(col)
            tips.addWidget(item, 1)
        self.tips_card.body.addLayout(tips)
        body.addWidget(self.tips_card)
        body.addStretch(1)

        # 底栏
        bar, lay = footer_bar(self)
        lay.addWidget(IconLabel("shield", "green", 15))
        lay.addWidget(make_label("扫描只读取文件内容，不会修改或删除任何文件", "dim"))
        lay.addStretch(1)
        self.start_btn = Button("开始扫描", "primary", icon="search",
                                height=44, icon_size=17, command=self.start_scan)
        self.start_btn.setFixedWidth(150)
        lay.addWidget(self.start_btn)
        outer.addWidget(bar)

        self._strict_changed(self.seg_strict.value())
        if self.settings.get("scan_adv_open"):
            self.adv_body.setVisible(True)
            self.btn_adv.setText("收起选项")
            self.btn_adv.set_icon_name("chevron-up")
        self._update_adv_summary()
        self._validate_path()

    def _detect_notes(self) -> list[str]:
        notes = ["照片检测最常用；视频需要逐帧解码，数量多时会慢一些。"]
        try:
            import dedup_photo_embed as pemb
            if pemb.available():
                notes.append(f"深度特征已启用（{pemb.model_path().name}）："
                             "重调色、大幅裁切更不容易漏判。")
            else:
                notes.append("深度特征未启用（可选增强，不影响查重）。")
        except Exception:
            pass
        return notes

    def _detect_row(self, parent_layout, title, desc, icon, color, dim,
                    value) -> ToggleSwitch:
        row = QHBoxLayout()
        row.setSpacing(12)
        row.addWidget(IconBubble(icon, color, dim, 38, 18))
        col = QVBoxLayout()
        col.setSpacing(2)
        col.addWidget(make_label(title, "rowTitle"))
        col.addWidget(make_label(desc, "rowDesc", wrap=True))
        row.addLayout(col, 1)
        sw = ToggleSwitch(checked=value)
        row.addWidget(sw, 0, Qt.AlignmentFlag.AlignVCenter)
        holder = QWidget()
        holder.setLayout(row)
        row.setContentsMargins(0, 5, 0, 5)
        parent_layout.addWidget(holder)
        return sw

    def _switch_row(self, parent, title, desc, value) -> ToggleSwitch:
        """一行「标题+说明+开关」；parent 可以是布局或卡片 body 布局。"""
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
        if isinstance(parent, QVBoxLayout):
            parent.addWidget(box)
        else:
            parent.addWidget(box, 1)
        return sw

    def _labeled_edit(self, layout, label, placeholder, value) -> QLineEdit:
        layout.addWidget(make_label(label, "fieldLabel", wrap=True))
        layout.addSpacing(4)
        edit = _edit(placeholder, value)
        layout.addWidget(edit)
        layout.addSpacing(8)
        return edit

    # ------------------------------------------------------------ 自适应
    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        self._on_resize()

    def _on_resize(self) -> None:
        want = self.win.height() >= 760
        self._tips_wanted = want
        if want != self._tips_shown:
            self._tips_shown = want
            self.tips_card.setVisible(want)

    # ------------------------------------------------------------ 选项取值
    def form(self) -> dict:
        return {
            "strictness": self.seg_strict.value(),
            "img_ncc": self.ncc_edit.text().strip(),
            "img_layout": self.layout_edit.text().strip(),
            "min_size": int(self.seg_size.value()),
            "exclude": self.exclude_edit.text().strip(),
            "ignore_paths": self.ignore_edit.text().strip(),
            "protect": self.protect_edit.text().strip(),
            "reference": self.reference_edit.text().strip(),
            "quick_scan": bool(self.sw_quick.isChecked()),
            "recursive": bool(self.sw_recursive.isChecked()),
            "cache": bool(self.sw_cache.isChecked()),
            "exact": bool(self.sw_exact.isChecked()),
            "photos": bool(self.sw_photo.isChecked()),
            "videos": bool(self.sw_video.isChecked()),
            "audio": bool(self.sw_audio.isChecked()),
            "names": bool(self.sw_name.isChecked()),
            "names_fuzzy": bool(self.sw_fuzzy.isChecked()),
        }

    def _strict_changed(self, value) -> None:
        self.strict_hint.setText(_STRICT_HINTS.get(value, ""))

    # ------------------------------------------------------------ 高级选项
    def _toggle_adv(self) -> None:
        show = self.adv_body.isHidden()
        self.adv_body.setVisible(show)
        self.btn_adv.setText("收起选项" if show else "高级选项")
        self.btn_adv.set_icon_name("chevron-up" if show else "chevron-down")
        self.settings["scan_adv_open"] = show
        try:
            self.settings.save()
        except Exception:
            pass

    def _update_adv_summary(self, *_args) -> None:
        if not hasattr(self, "adv_summary"):
            return
        fields = [getattr(self, name, None) for name in
                  ("ncc_edit", "layout_edit", "exclude_edit", "ignore_edit",
                   "protect_edit", "reference_edit")]
        count = sum(1 for edit in fields if edit is not None and edit.text().strip())
        if not count:
            self.adv_summary.setText("阈值 / 排除 / 保护目录" if self.adv_body.isHidden() else "")
            self.adv_summary.setProperty("tone", "faint")
        else:
            self.adv_summary.setText(f"已设 {count} 项")
            self.adv_summary.setProperty("tone", "accent")
        self.adv_summary.style().unpolish(self.adv_summary)
        self.adv_summary.style().polish(self.adv_summary)

    # ------------------------------------------------------------ 路径校验 / 拖放
    def _path_edited(self, _text: str) -> None:
        self._validate_timer.start()

    def _validate_path(self) -> None:
        raw = self.path_card.text().strip().strip('"')
        raw = os.path.expandvars(os.path.expanduser(raw))
        if not raw:
            self.path_card.set_hint("可直接输入或粘贴路径，也可以把文件夹拖到卡片上")
            self.path_card.set_state(None)
            return
        if Path(raw).is_dir():
            self.path_card.set_hint("目录存在，回车或点右下角「开始扫描」", "green")
            self.path_card.set_state("ok")
        else:
            self.path_card.set_hint("找不到这个文件夹，检查一下路径", "red")
            self.path_card.set_state("bad")

    def _on_dropped(self, path: str) -> None:
        self._validate_path()
        self.start_scan()

    # ------------------------------------------------------------ 缓存
    def clear_cache(self) -> None:
        if self.win.scanning:
            self.win.toast("扫描进行中，稍后再清理缓存", "warn")
            return
        from dedup_cache import cache_info, clear_all
        count, size = cache_info()
        if not count and not size:
            self.win.toast("指纹缓存已经是空的", "info")
            return
        if dialogs.confirm(
                self.win, "清理指纹缓存",
                f"缓存里有 {count:,} 条指纹，占用 {core.human_size(size)}。\n"
                "清理后下次扫描会重新计算指纹，变慢一些。",
                ok_text="清理", cancel_text="取消", icon="trash") != "ok":
            return
        freed = clear_all()
        self.win.log(f"已清理指纹缓存，释放 {core.human_size(freed)}", "ok")
        self.win.toast(f"已清理缓存，释放 {core.human_size(freed)}", "ok")

    # ------------------------------------------------------------ 扫描方案
    def _save_presets(self) -> None:
        self.settings.save()

    def save_preset(self) -> None:
        raw = self.path_card.text().strip().strip('"')
        default = (Path(raw).name if raw else "") or "我的方案"
        name = dialogs.prompt(
            self.win, "保存扫描方案",
            "把当前目录和扫描选项存成一个方案，下次一键载入。",
            value=default, ok_text="保存", icon="save")
        if not name:
            return
        presets = self.settings.get("scan_presets", {})
        if not isinstance(presets, dict):
            presets = {}
        if name in presets and dialogs.confirm(
                self.win, "覆盖已有方案",
                f"已经存在名为「{name}」的方案，要覆盖它吗？",
                ok_text="覆盖", cancel_text="取消", icon="warning") != "ok":
            return
        presets[name] = dict(self.form())
        presets[name]["path"] = raw
        self.settings["scan_presets"] = presets
        self._save_presets()
        self.win.log(f"已保存扫描方案：{name}", "ok")
        self.win.toast(f"已保存方案「{name}」", "ok")

    def _preset_menu(self) -> None:
        presets = self.settings.get("scan_presets", {})
        if not isinstance(presets, dict):
            presets = {}
        menu = QMenu(self)
        if presets:
            for name in sorted(presets):
                act = menu.addAction(name)
                act.triggered.connect(lambda _=False, n=name: self.apply_preset(n))
            menu.addSeparator()
            remove = menu.addMenu("删除方案")
            for name in sorted(presets):
                act = remove.addAction(f"删除：{name}")
                act.triggered.connect(lambda _=False, n=name: self._delete_preset(n))
            menu.addSeparator()
        act = menu.addAction("保存当前为方案…")
        act.triggered.connect(self.save_preset)
        menu.exec(self.btn_preset.mapToGlobal(
            self.btn_preset.rect().bottomLeft()))

    def _delete_preset(self, name: str) -> None:
        presets = self.settings.get("scan_presets", {})
        if isinstance(presets, dict):
            presets.pop(name, None)
            self.settings["scan_presets"] = presets
            self._save_presets()
        self.win.toast(f"已删除方案「{name}」", "info")

    def apply_preset(self, name: str) -> None:
        data = (self.settings.get("scan_presets", {}) or {}).get(name)
        if not isinstance(data, dict):
            return
        if data.get("path"):
            self.path_card.set_text(data["path"])
        self.seg_strict.set_value(data.get("strictness", "standard"))
        self._strict_changed(self.seg_strict.value())
        self.seg_size.set_value(int(data.get("min_size", 0)))
        self.exclude_edit.setText(data.get("exclude", ""))
        self.protect_edit.setText(data.get("protect", ""))
        self.reference_edit.setText(data.get("reference", ""))
        self.ignore_edit.setText(data.get("ignore_paths", ""))
        for sw, key in ((self.sw_recursive, "recursive"),
                        (self.sw_cache, "cache"),
                        (self.sw_quick, "quick_scan"),
                        (self.sw_exact, "exact"), (self.sw_photo, "photos"),
                        (self.sw_video, "videos"), (self.sw_audio, "audio"),
                        (self.sw_name, "names"), (self.sw_fuzzy, "names_fuzzy")):
            sw.set_value(bool(data.get(key, self.settings.get(key, False))))
        if not core.video_available():
            self.sw_video.set_value(False)
        self._validate_path()
        self._update_adv_summary()
        self.win.log(f"已载入扫描方案：{name}", "info")
        self.win.toast(f"已载入方案「{name}」", "ok")

    # ------------------------------------------------------------ 路径与扫描
    def set_path(self, path) -> None:
        self.path_card.set_text(str(path or ""))
        self._validate_path()

    def browse(self) -> None:
        current = self.path_card.text().strip().strip('"')
        initial = current if current and os.path.isdir(current) else str(Path.home())
        chosen = QFileDialog.getExistingDirectory(
            self, "选择要扫描的文件夹", initial,
            QFileDialog.Option.ShowDirsOnly)
        if chosen:
            self.path_card.set_text(os.path.normpath(chosen))
            self._validate_path()
            self.path_card.edit.setFocus()

    def on_show(self) -> None:
        if not self.path_card.text():
            self.path_card.edit.setFocus()

    def start_scan(self) -> None:
        if self.win.scanning:
            self.win.show_page("results")
            return
        raw = self.path_card.text().strip().strip('"')
        raw = os.path.expandvars(os.path.expanduser(raw))
        if not raw:
            dialogs.alert(self.win, "还没有选择文件夹", "请先选择一个要扫描的目录。",
                          icon="folder")
            return
        root = Path(raw)
        if not root.is_dir():
            dialogs.alert(self.win, "目录不存在", f"找不到这个文件夹：\n{root}",
                          icon="warning")
            return
        if core.is_filesystem_root(root):
            if dialogs.confirm(
                    self.win, "扫描整个盘符？",
                    "你选择的是盘符根目录，扫描可能耗时很久。确定要继续吗？",
                    ok_text="继续扫描", cancel_text="取消",
                    icon="warning") != "ok":
                return
        if core.is_system_area(root):
            if dialogs.confirm(
                    self.win, "扫描系统区域？",
                    "这个目录在系统区域（Windows、Program Files 或 AppData）里，\n"
                    "清理时误删系统文件可能导致系统出问题。确定要继续吗？",
                    ok_text="继续扫描", cancel_text="取消",
                    icon="warning") != "ok":
                return

        form = self.form()
        keep_rule = self.settings.get("keep_rule", "best")
        try:
            opts = scan_svc.build_options(root, form, keep_rule)
        except Exception as exc:
            dialogs.alert(self.win, "扫描选项有误", str(exc), icon="warning")
            return
        # 存回设置，下次打开还在
        self.settings.update({
            "img_ncc": form["img_ncc"],
            "img_layout": form["img_layout"],
            "ignore_paths": form["ignore_paths"],
        })
        self.settings.save()
        if not scan_svc.has_any_kind(opts):
            dialogs.alert(self.win, "没有选择检测类型",
                          "至少勾选一种检测内容，或者直接按「开始扫描」使用默认选项。",
                          icon="warning")
            return

        self.settings.update({
            "last_dir": str(root),
            "strictness": form["strictness"],
            "min_size": form["min_size"],
            "exclude": form["exclude"],
            "protect": form["protect"],
            "reference": form["reference"],
            "quick_scan": form["quick_scan"],
            "recursive": form["recursive"],
            "exact": opts.exact,
            "photos": opts.photos,
            "videos": opts.videos,
            "audio": opts.audio,
            "names": opts.names,
            "names_fuzzy": opts.names_fuzzy,
            "cache": opts.cache,
            "keep_rule": opts.keep_rule,
        })
        self.settings.save()
        self.win.record_recent(str(root))
        self.win.show_page("results")
        self.win.results_page.start_scan(opts)
