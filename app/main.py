"""图形界面入口：python main.py [目录] [--page ...] [--scan 目录]。"""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from app.ui.main_window import MainWindow
    from app.core import runtime
else:
    from .ui.main_window import MainWindow
    from .core import runtime


def set_dpi_awareness() -> None:
    if os.name != "nt":
        return
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def main(argv=None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description="重复文件清理器（图形界面）")
    parser.add_argument("dir", nargs="?", default=None, help="启动后预填的文件夹")
    parser.add_argument("--page", default="scan",
                        choices=["scan", "results", "logs", "organize",
                                 "rename", "watermark"])
    parser.add_argument("--scan", default=None, help="启动后自动扫描该目录（调试用）")
    parser.add_argument("--screenshot", default=None, help="截图后退出（调试用）")
    parser.add_argument("--shot-delay", type=int, default=1800)
    args = parser.parse_args(argv)

    set_dpi_awareness()
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    app = QApplication(sys.argv[:1])
    app.setApplicationName("Dedup")
    win = MainWindow(initial_dir=args.dir, start_page=args.page)

    if args.dir:
        win.organize_page.path_card.set_text(args.dir)
        win.rename_page.path_card.set_text(args.dir)
        if args.page == "organize":
            QTimer.singleShot(400, win.organize_page.preview)
        elif args.page == "rename":
            QTimer.singleShot(400, win.rename_page._changed)

    if args.scan:
        root = Path(args.scan)
        if root.is_dir():
            win.scan_page.set_path(str(root))
            QTimer.singleShot(300, win.scan_page.start_scan)

    win.show()

    if args.screenshot:
        attempts = {"n": 0}

        def capture() -> None:
            attempts["n"] += 1
            ok = False
            try:
                app.processEvents()
                pix = win.grab()
                if not pix.isNull() and pix.save(args.screenshot):
                    ok = True
            except Exception:
                ok = False
            if not ok and attempts["n"] <= 5:
                QTimer.singleShot(300, capture)
                return
            win._closed = True
            try:
                win.thumbs.stop()
                win.runner.shutdown(300)
            except Exception:
                pass
            app.quit()

        QTimer.singleShot(args.shot_delay, capture)

    rc = app.exec()
    # QPixmap 缓存要在 QGuiApplication 销毁前放掉，否则解释器退出时释放会崩
    try:
        from app.ui import icons
        icons.clear_cache()
    except Exception:
        pass
    return rc


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        runtime.write_crash_log(traceback.format_exc())
        try:
            input("\n出错了，按回车退出…")
        except Exception:
            pass
