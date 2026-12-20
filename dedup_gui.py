"""Dedup · 重复文件清理器 —— 图形界面入口（兼容旧文件名）。

界面已迁移到 PySide6（代码在 app/ 包里）。这里只留一层壳：
`python dedup_gui.py [目录]`、旧快捷方式和脚本照常可用，
参数与 main.py 完全一致（见 app/main.py）。
"""
from __future__ import annotations

import sys
import traceback


def main() -> int:
    try:
        import PySide6  # noqa: F401
    except Exception:
        print("缺少界面依赖 PySide6。请先执行：\n\n    pip install PySide6\n")
        return 1
    from app.core import runtime
    from app.main import main as run

    try:
        return run()
    except Exception:
        traceback.print_exc()
        runtime.write_crash_log(traceback.format_exc())
        try:
            input("\n出错了，按回车退出…")
        except Exception:
            pass
        return 1


if __name__ == "__main__":
    sys.exit(main())
