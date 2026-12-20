"""新版 PySide6 界面的轻量测试：离屏运行，不弹真窗口。"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def _pump(app, seconds: float = 0.05):
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        time.sleep(0.005)


def test_theme_palette_and_qss(qapp):
    from app.ui import theme

    assert theme.normalize_name("day") == "light"
    assert theme.normalize_name("whatever") == "dark"
    theme.set_palette("dark")
    dark = theme.palette()
    theme.set_palette("light")
    light = theme.palette()
    assert dark["bg"] != light["bg"]
    for p in (dark, light):
        qss = theme.build_qss()
        assert "$" not in qss
        assert len(qss) > 1000
    theme.set_palette("dark")


def test_segmented_and_toggle(qapp):
    from app.ui.widgets import Segmented, ToggleSwitch

    seen = []
    seg = Segmented([("a", "A"), ("b", "B")], value="a",
                    command=seen.append)
    seg.set_value("b")
    assert seg.value() == "b" and seen == []      # 静默设值不触发回调
    seg._pick("a", True)
    assert seg.value() == "a" and seen == ["a"]

    calls = []
    sw = ToggleSwitch(checked=False, command=calls.append)
    sw.set_value(True)
    assert sw.isChecked() and calls == []
    sw.setChecked(False)
    assert calls == [False]


def test_task_runner_progress_and_error(qapp, monkeypatch):
    import app.core.worker as worker_mod
    from app.core.worker import TaskRunner

    monkeypatch.setattr(worker_mod, "write_crash_log", lambda *a, **k: None)
    runner = TaskRunner()
    ok, progress = [], []

    def work(handle):
        handle.report(("step", 1))
        return 42

    handle = runner.submit(work, on_ok=ok.append, on_progress=progress.append,
                           name="t-ok")
    end = time.time() + 3
    while time.time() < end and not handle.done:
        _pump(qapp, 0.02)
    assert handle.done and ok == [42]
    assert progress == [("step", 1)]

    errors = []

    def boom(_handle):
        raise ValueError("炸了")

    handle = runner.submit(boom, on_err=lambda exc, tb: errors.append(exc),
                           name="t-err")
    end = time.time() + 3
    while time.time() < end and not handle.done:
        _pump(qapp, 0.02)
    assert handle.done and len(errors) == 1
    assert isinstance(errors[0], ValueError)
    runner.shutdown(300)


def test_main_window_pages_and_close(qapp, tmp_path, monkeypatch):
    import app.core.runtime as runtime
    import app.core.settings as settings_mod

    monkeypatch.setattr(settings_mod, "SETTINGS_PATH", tmp_path / "s.json")
    monkeypatch.setattr(runtime, "check_for_update", lambda *a, **k: None)

    from app.ui.main_window import MainWindow

    win = MainWindow()
    try:
        assert set(win.pages) == {"scan", "results", "logs", "organize",
                                  "rename", "watermark"}
        for name in win.pages:
            win.show_page(name)
            _pump(qapp, 0.02)
            assert win.stack.currentWidget() is win.pages[name]
        # 空结果时结果页应停在空态视图（回归：视图没加进 QStackedWidget 会整页空白）
        win.show_page("results")
        rp = win.results_page
        assert rp.stack.currentWidget() is rp.empty_view
        # 扫描表单能正常读出默认值
        form = win.scan_page.form()
        assert form["exact"] is True and "strictness" in form
        win.set_theme("light")
        assert win._theme_name == "light"
        win.set_theme("dark")
        assert win._theme_name == "dark"
    finally:
        win._closed = True
        win.close()
        win.thumbs.stop()
        win.runner.shutdown(200)
        _pump(qapp, 0.05)
