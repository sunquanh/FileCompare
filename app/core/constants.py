"""应用级常量与默认设置。"""
from __future__ import annotations

APP_NAME = "Dedup"
APP_CN = "重复文件清理器"
VERSION = "3.0"

# 「只看差异」把没差异的区域压到的亮度比例，界面上按百分比给三档
DIM_DEFAULT = 0.62

DEFAULTS = {
    "last_dir": "",
    "recent_dirs": [],
    "strictness": "standard",
    "min_size": 0,
    "exclude": "",
    "recursive": True,
    "exact": True,
    "photos": True,
    "videos": True,
    "audio": True,
    "names": True,
    "names_fuzzy": False,
    "protect": "",
    "reference": "",
    "quick_scan": False,
    "cache": True,
    "scan_adv_open": False,
    "check_update": True,
    "keep_rule": "best",
    "sort_key": "wasted",
    "theme": "dark",
    "scan_presets": {},
    "geometry": "",
    "img_ncc": "",
    "img_layout": "",
    "ignore_paths": "",
    # 整理工具
    "org_dir": "",
    "org_mode": "type",
    "org_granularity": "month",
    "org_exif": True,
    "org_recursive": True,
    "org_two_level": True,
    "org_action": "move",
    # 重命名工具
    "ren_dir": "",
    "ren_recursive": False,
    "ren_find": "",
    "ren_replace": "",
    "ren_use_replace": False,
    "ren_icase": True,
    "ren_prefix": "",
    "ren_suffix": "",
    "ren_use_template": False,
    "ren_template": "{原名}_{n}",
    "ren_start": "1",
    "ren_width": 2,
    "ren_case": "none",
    # 去水印工具
    "wm_photo": "",
    "wm_boxes": [],
    "wm_preset": "rb",
    "wm_left": "70.0",
    "wm_top": "86.0",
    "wm_width": "28.5",
    "wm_height": "12.5",
    "wm_subdir": True,
    "wm_strip_gps": False,
    "wm_method": "auto",
    "wm_hq": False,
    "wm_pm": False,
    "wm_tiled": False,
}
