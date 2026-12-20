"""系统小工具：打开/定位文件、崩溃日志、版本比较。"""
from __future__ import annotations

import os
import subprocess
import traceback
from pathlib import Path

from dedup_core import app_dir

from .constants import VERSION


def reveal(path) -> None:
    """在资源管理器中定位文件。

    用列表参数调用，不经过 cmd.exe，文件名里的引号和 & 不会变成命令。
    """
    path = str(path)
    try:
        if os.name == "nt":
            subprocess.Popen(["explorer", f"/select,{path}"])
        else:
            subprocess.Popen(["xdg-open", os.path.dirname(path)])
    except Exception:
        try:
            os.startfile(os.path.dirname(path))
        except Exception:
            pass


def open_path(path) -> None:
    try:
        os.startfile(str(path))
    except Exception:
        pass


def short_root(path) -> str:
    """结果页副标题用短目录名，避免长路径把右侧按钮挤扁。"""
    try:
        p = Path(path)
        return p.name or str(p)
    except Exception:
        return str(path)


def write_crash_log(text: str) -> None:
    """把异常堆栈写进数据目录。

    打包成 exe 后没有控制台，traceback.print_exc() 等于把错误丢掉，
    出问题时既看不到也查不到。
    """
    try:
        path = app_dir() / "dedup_error.log"
        try:
            if path.exists() and path.stat().st_size > (2 << 20):
                path.unlink()
        except OSError:
            pass
        with open(path, "a", encoding="utf-8") as handle:
            handle.write("\n" + str(text).rstrip() + "\n")
    except Exception:
        pass


def parse_version(text):
    """把 v2.6 / 2.6.1 这类版本号解析成数字元组，解析失败返回 None。"""
    parts = (text or "").strip().lstrip("vV").split(".")
    try:
        nums = tuple(int(p) for p in parts if p != "")
    except ValueError:
        return None
    return nums or None


def is_newer_version(latest, current) -> bool:
    """latest 是否比 current 新（纯比较，不联网）。"""
    a, b = parse_version(latest), parse_version(current)
    return bool(a and b and a > b)


def check_for_update(timeout: float = 5.0):
    """查 GitHub 最新 Release；有新版返回 tag，否则返回 None。不下载。"""
    import json as _json
    import urllib.request
    try:
        req = urllib.request.Request(
            "https://api.github.com/repos/sunquanh/FileCompare/releases/latest",
            headers={"User-Agent": "FileCompare",
                     "Accept": "application/vnd.github+json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = _json.loads(resp.read().decode("utf-8"))
        tag = str(data.get("tag_name") or "")
        if tag and is_newer_version(tag, VERSION):
            return tag
    except Exception:
        pass
    return None


def format_exc(exc: BaseException) -> str:
    return "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
