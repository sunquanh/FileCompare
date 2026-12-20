"""批量重命名服务：规则 → 计划 → 执行（两阶段、可撤销）。"""
from __future__ import annotations

from pathlib import Path

import dedup_tools as tools


def make_options(*, find="", replace="", use_replace=False, case_insensitive=True,
                 prefix="", suffix="", use_template=False, template="{原名}_{n}",
                 start=1, width=2, letter_case="none", recursive=False):
    return tools.RenameOptions(
        find=find, replace=replace, use_replace=use_replace,
        case_insensitive=case_insensitive, prefix=prefix, suffix=suffix,
        use_template=use_template, template=template or "{原名}",
        num_start=start, num_step=1, num_width=int(width),
        letter_case=letter_case, recursive=recursive,
    )


def build_plan(root, options, cancel=None):
    return tools.build_rename_plan(Path(root), options, cancel=cancel)


def last_manifest():
    return tools.last_manifest("rename")


def read_manifest(path):
    return tools.read_manifest(Path(path))


def apply_plan(rows, root=None, on_progress=None, cancel=None):
    """执行改名；边执行边写记录，进程中断也能撤销已完成部分。

    返回 (done, failed, manifest_path或"")。
    """
    partial = {"path": None}

    def journal(records):
        try:
            if partial["path"] is None:
                partial["path"] = tools.save_manifest("rename", root, records)
            else:
                tools.rewrite_manifest(partial["path"], records)
        except Exception:
            pass

    done, failed, records = tools.apply_rename_plan(
        rows, on_progress=on_progress, cancel=cancel, on_record=journal)
    manifest = ""
    if records:
        if partial["path"] is not None:
            tools.rewrite_manifest(partial["path"], records)
            manifest = str(partial["path"])
        else:
            manifest = str(tools.save_manifest("rename", root, records))
    return done, failed, manifest


def undo(manifest_path):
    path = Path(manifest_path)
    done, failed, skipped = tools.undo_manifest(path)
    if not failed and not skipped:
        try:
            path.unlink()
        except Exception:
            pass
    return done, failed
