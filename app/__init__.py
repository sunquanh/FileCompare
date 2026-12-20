"""Dedup · 重复文件清理器 —— PySide6 版界面。

包结构：
  app.core      常量、设置、后台任务、缩略图、版本检查
  app.services  界面与查重/整理/去水印引擎之间的服务层
  app.ui        主题、图标、通用控件、主窗口与各页面
"""
from __future__ import annotations

__all__ = ["__version__"]
__version__ = "3.0"
