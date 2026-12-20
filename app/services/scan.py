"""扫描服务：把界面表单转成 ScanOptions，并封装清理/还原/导出等后端调用。"""
from __future__ import annotations

import os
import re
from pathlib import Path

import dedup_core as core
import dedup_tools as tools
from dedup_models import ScanOptions

_SPLIT = r"[,，;；\n]+"


def split_paths(text: str, expand: bool = True) -> tuple[str, ...]:
    """逗号/分号/换行分隔的路径列表 → 元组，去掉空项并按需展开环境变量。"""
    out = []
    for piece in re.split(_SPLIT, (text or "").strip()):
        piece = piece.strip().strip('"')
        if not piece:
            continue
        out.append(os.path.expandvars(os.path.expanduser(piece)) if expand else piece)
    return tuple(out)


def split_words(text: str) -> tuple[str, ...]:
    """排除目录：空格、逗号、分号都算分隔符。"""
    return tuple(x for x in re.split(r"[,，;；\s]+", (text or "").strip()) if x)


def strict_values(strictness: str, ncc_text: str = "", layout_text: str = "") -> dict:
    """预设阈值 + 自定义覆盖（填了就覆盖预设，非法值忽略）。"""
    vals = dict(core.PRESETS.get(strictness, core.PRESETS["standard"]))
    try:
        ncc = float((ncc_text or "").strip())
        if 0 < ncc <= 1:
            vals["img_ncc"] = ncc
    except (ValueError, AttributeError):
        pass
    try:
        layout = float((layout_text or "").strip())
        if layout > 0:
            vals["img_layout"] = layout
    except (ValueError, AttributeError):
        pass
    return vals


def build_options(root, form: dict, keep_rule: str = "best") -> ScanOptions:
    """界面表单（dict）→ ScanOptions。纯函数，方便单测。"""
    vals = strict_values(form.get("strictness", "standard"),
                         form.get("img_ncc", ""), form.get("img_layout", ""))
    return ScanOptions(
        root=Path(root),
        exact=bool(form.get("exact", True)),
        photos=bool(form.get("photos", True)),
        videos=bool(form.get("videos", True)),
        audio=bool(form.get("audio", True)),
        names=bool(form.get("names", True)),
        names_fuzzy=bool(form.get("names_fuzzy", False)),
        cache=bool(form.get("cache", True)),
        img_dist=vals["img_dist"],
        img_fine=vals["img_fine"],
        img_hist=vals["img_hist"],
        img_ncc=vals["img_ncc"],
        img_layout=vals["img_layout"],
        vid_dist=vals["vid_dist"],
        vid_fine=vals["vid_fine"],
        vid_ratio=vals["vid_ratio"],
        name_ratio=vals["name_ratio"],
        min_size=int(form.get("min_size", 0) or 0),
        exclude=split_words(form.get("exclude", "")),
        protect=split_paths(form.get("protect", "")),
        reference_dirs=split_paths(form.get("reference", "")),
        quick_scan=bool(form.get("quick_scan", False)),
        recursive=bool(form.get("recursive", True)),
        keep_rule=keep_rule,
        ignore_paths=split_paths(form.get("ignore_paths", "")),
    )


def has_any_kind(options: ScanOptions) -> bool:
    return bool(options.exact or options.photos or options.videos
                or options.audio or options.names)


# ---------------------------------------------------------------- 结果准备
def prepare_result(result, keep_rule: str = "best"):
    """按保留策略给每组定 keep，返回 (默认勾选集合, 大小表, 受保护表)。"""
    selection: set[str] = set()
    size_map: dict[str, int] = {}
    protected: dict[str, bool] = {}
    for group in result.groups:
        group.keep = core._pick_keep(group.kind, group.items, keep_rule, result.root)
        selection |= group.default_selection()
        for item in group.items:
            key = str(item.path)
            size_map[key] = item.size
            if item.protected:
                protected[key] = True
    return selection, size_map, protected


def reapply_keep_rule(result, keep_rule: str):
    """换保留策略后重挑每组保留项，返回新的默认勾选集合。"""
    selection: set[str] = set()
    for group in result.groups:
        group.keep = core._pick_keep(group.kind, group.items, keep_rule, result.root)
    for group in result.groups:
        selection |= group.default_selection()
    return selection


def prune_removed(result, removed: set[str], keep_rule: str = "best"):
    """从结果里去掉已处理的文件（删除/硬链接共用）。原地改 result.groups。"""
    remain = []
    for group in result.groups:
        keep_path = (str(group.items[group.keep].path)
                     if 0 <= group.keep < len(group.items) else None)
        group.items = [i for i in group.items if str(i.path) not in removed]
        if len(group.items) < 2:
            continue
        idx = next((i for i, it in enumerate(group.items)
                    if str(it.path) == keep_path), None)
        group.keep = (idx if idx is not None
                      else core._pick_keep(group.kind, group.items, keep_rule))
        remain.append(group)
    result.groups = remain
    return remain


def blocked_for_cleanup(result, paths: list[str], protected: dict) -> tuple[list[str], list[str]]:
    """最后一道闸：保护目录里的文件、各组保留项、重复目录成员不进入清理表。"""
    groups = result.groups if result else []
    keep = {str(grp.items[grp.keep].path) for grp in groups
            if 0 <= grp.keep < len(grp.items)}
    dir_paths = {str(i.path) for grp in groups
                 if grp.kind == core.KIND_DIR for i in grp.items}
    blocked = [p for p in paths
               if protected.get(p) or p in keep or p in dir_paths]
    allowed = [p for p in paths
               if p not in keep and not protected.get(p) and p not in dir_paths]
    return allowed, blocked


def hardlink_plan(result, paths: list[str], protected: dict):
    """硬链接替换计划：返回 (allowed, blocked, keep_of)。"""
    groups = result.groups if result else []
    keep = {str(grp.items[grp.keep].path) for grp in groups
            if 0 <= grp.keep < len(grp.items)}
    dir_paths = {str(i.path) for grp in groups
                 if grp.kind == core.KIND_DIR for i in grp.items}
    blocked = [p for p in paths if protected.get(p) or p in keep]
    allowed = [p for p in paths
               if p not in keep and not protected.get(p) and p not in dir_paths]
    keep_of = {}
    for grp in groups:
        if grp.kind == core.KIND_DIR:
            continue
        if 0 <= grp.keep < len(grp.items):
            kp = str(grp.items[grp.keep].path)
            for item in grp.items:
                keep_of[str(item.path)] = kp
    return allowed, blocked, keep_of


# ---------------------------------------------------------------- 执行类
def save_scan_history(result) -> None:
    tools.save_scan_history(result.root, result.groups,
                            result.file_count, result.elapsed)


def export_report(path, result) -> None:
    if str(path).lower().endswith(".json"):
        core.export_report_json(path, result.groups, result.root)
    else:
        core.export_report(path, result.groups, result.root)


def delete_paths(paths: list[str], recycle: bool):
    if recycle:
        return core.recycle_paths(paths)
    return core.permanent_delete(paths)


def restore_manifest(manifest_path: Path) -> tuple[list, list]:
    """从上次清理记录还原：回收站文件放回原位，硬链接恢复成普通文件。"""
    data = tools.read_manifest(manifest_path)
    if not isinstance(data, dict):
        raise ValueError("清理记录损坏")
    items = data.get("items", [])
    if not isinstance(items, list):
        raise ValueError("清理记录损坏")
    recycle_paths = [r.get("src") for r in items
                     if isinstance(r, dict) and r.get("act") == "recycle"
                     and r.get("src")]
    hardlink_records = [r for r in items
                        if isinstance(r, dict) and r.get("act") == "hardlink"
                        and r.get("src") and r.get("dst")]
    restored: list = []
    failed: list = []
    try:
        if recycle_paths:
            done, bad = core.restore_from_recycle(recycle_paths)
            restored.extend(done)
            failed.extend(bad)
        if hardlink_records:
            done, bad = core.restore_hardlinks(hardlink_records)
            restored.extend(done)
            failed.extend(bad)
    except Exception:
        all_paths = recycle_paths + [r["src"] for r in hardlink_records]
        failed = [p for p in all_paths if p not in restored]
    return restored, failed


def last_cleanup_manifest():
    try:
        return tools.last_restorable_cleanup()
    except Exception:
        return None
