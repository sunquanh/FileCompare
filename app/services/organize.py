"""文件整理服务：生成计划、执行、边执行边写操作记录、撤销。"""
from __future__ import annotations

from pathlib import Path

import dedup_tools as tools


def build_plan(root, mode="type", granularity="month", use_exif=True,
               recursive=True, two_level=True, cancel=None):
    return tools.build_organize_plan(
        Path(root), mode=mode, granularity=granularity, use_exif=use_exif,
        recursive=recursive, two_level=two_level, cancel=cancel)


def last_manifest():
    """最近一次可撤销的整理/移动记录；没有返回 None。"""
    return tools.last_manifest_multi("organize", "finder")


def read_manifest(path):
    return tools.read_manifest(Path(path))


def apply_plan(rows, action="move", cleanup_empty=False, root=None,
               on_progress=None, cancel=None):
    """执行整理计划；边执行边写记录，进程被中断时已移动的文件也能撤销。

    返回 (done, failed, manifest_path或"", removed_dirs)。
    """
    partial = {"path": None}

    def journal(records):
        try:
            if partial["path"] is None:
                partial["path"] = tools.save_manifest("organize", root, records)
            else:
                tools.rewrite_manifest(partial["path"], records)
        except Exception:
            pass

    done, failed, records, _reasons = tools.apply_organize_plan(
        rows, action=action, on_progress=on_progress, cancel=cancel,
        on_record=journal)
    removed = []
    if cleanup_empty and action == "move" and records:
        dirs = {str(Path(r["src"]).parent) for r in records}
        tools._remove_empty_dir_chains(dirs, [str(root)], on_removed=removed.append)
    manifest = ""
    if records:
        if partial["path"] is not None:
            tools.rewrite_manifest(partial["path"], records)
            manifest = str(partial["path"])
        else:
            manifest = str(tools.save_manifest("organize", root, records))
    return done, failed, manifest, len(removed)


def undo(manifest_path):
    """撤销一次整理；全部成功时删除记录文件。返回 (done, failed)。"""
    path = Path(manifest_path)
    done, failed, skipped = tools.undo_manifest(
        path, on_progress=lambda d, t, n: None)
    if not failed and not skipped:
        try:
            path.unlink()
        except Exception:
            pass
    return done, failed
