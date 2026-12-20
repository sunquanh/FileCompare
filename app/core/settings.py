"""设置读写：与旧版 Tk 界面共用 dedup_settings.json，升级不丢配置。

写文件先写临时文件再原子替换：直接覆盖时若恰好崩溃/断电，会留下半截
JSON，下次启动整份设置（含保护目录列表）就全丢了。
"""
from __future__ import annotations

import json
from pathlib import Path

from dedup_core import app_dir

from .constants import DEFAULTS

SETTINGS_PATH = app_dir() / "dedup_settings.json"
LEGACY_SETTINGS = Path(__file__).resolve().parents[2] / "dedup_settings.json"


class Settings:
    """带默认值的设置字典，`save()` 原子落盘。"""

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else SETTINGS_PATH
        self.data = self._load()

    def _load(self) -> dict:
        data = dict(DEFAULTS)
        # 旧版把设置写在程序目录里；便携版首次启动时搬过来
        if not self.path.exists() and LEGACY_SETTINGS.exists():
            try:
                self.path.write_text(LEGACY_SETTINGS.read_text(encoding="utf-8"),
                                     encoding="utf-8")
            except Exception:
                pass
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                data.update({k: raw[k] for k in DEFAULTS if k in raw})
        except Exception:
            pass
        return data

    def get(self, key: str, default=None):
        if key in self.data:
            return self.data[key]
        if key in DEFAULTS:
            return DEFAULTS[key]
        return default

    def set(self, key: str, value) -> None:
        self.data[key] = value

    def update(self, values: dict) -> None:
        self.data.update(values)

    def __getitem__(self, key):
        return self.get(key)

    def __setitem__(self, key, value):
        self.set(key, value)

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temp = self.path.with_name(self.path.name + ".tmp")
            temp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2),
                            encoding="utf-8")
            temp.replace(self.path)
        except Exception:
            pass
