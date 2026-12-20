"""重复文件清理器入口（PySide6 界面）。保留旧文件名以兼容快捷方式与打包脚本。"""
from __future__ import annotations

import sys
import traceback


def _run() -> int:
    try:
        import PySide6  # noqa: F401
    except Exception:
        print("缺少界面依赖 PySide6。请先执行：\n\n    pip install PySide6\n")
        return 1
    from app.core import runtime
    from app.main import main

    try:
        return main()
    except Exception:
        traceback.print_exc()
        runtime.write_crash_log(traceback.format_exc())
        try:
            input("\n出错了，按回车退出…")
        except Exception:
            pass
        return 1


if __name__ == "__main__":
    sys.exit(_run())
