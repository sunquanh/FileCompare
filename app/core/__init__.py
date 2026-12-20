"""核心层：常量、设置、运行时、任务与缩略图服务。"""
from __future__ import annotations

from .constants import APP_CN, APP_NAME, DEFAULTS, DIM_DEFAULT, VERSION
from .settings import Settings, SETTINGS_PATH
from .worker import TaskHandle, TaskRunner

__all__ = [
    "APP_NAME", "APP_CN", "VERSION", "DEFAULTS", "DIM_DEFAULT",
    "Settings", "SETTINGS_PATH", "TaskRunner", "TaskHandle",
]
