"""页面包：每个页面一个模块，按需导入。"""
from __future__ import annotations

from .base import Page, ScrollBody, footer_bar, make_header
from .logs import LogPage

__all__ = ["Page", "ScrollBody", "footer_bar", "make_header", "LogPage"]
