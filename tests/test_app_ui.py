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


def _new_window(qapp, tmp_path, monkeypatch, start_page=None):
    """用临时设置文件起一个离屏主窗口，避免污染真实配置。"""
    import app.core.runtime as runtime
    import app.core.settings as settings_mod

    monkeypatch.setattr(settings_mod, "SETTINGS_PATH", tmp_path / "s.json")
    monkeypatch.setattr(runtime, "check_for_update", lambda *a, **k: None)
    from app.ui.main_window import MainWindow

    return MainWindow(start_page=start_page)


def _close_window(win, qapp):
    win._closed = True
    win.close()
    win.thumbs.stop()
    win.runner.shutdown(200)
    _pump(qapp, 0.05)


def test_path_card_state_and_drop(qapp, tmp_path):
    from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
    from PySide6.QtGui import QDropEvent
    from app.ui.widgets import PathCard

    card = PathCard("扫描目录", "默认提示")
    got = []
    card.dropped.connect(got.append)
    folder = tmp_path / "photos"
    folder.mkdir()
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(folder))])
    assert PathCard._first_local(mime) == os.path.normpath(str(folder))
    assert PathCard._first_local(QMimeData()) == ""

    ev = QDropEvent(QPointF(5, 5), Qt.DropAction.CopyAction, mime,
                    Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    card.dropEvent(ev)
    assert got == [os.path.normpath(str(folder))]
    assert card.text() == os.path.normpath(str(folder))
    assert card.property("drop") is False

    card.set_state("ok")
    assert card.edit.property("state") == "ok"
    card.set_hint("找不到", "red")
    assert card.hint_label.property("tone") == "red"
    card.set_state(None)
    assert card.edit.property("state") == ""


def test_split_pane_modes_and_box_drag(qapp):
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QImage, QMouseEvent
    from app.ui.imageview import SplitPane

    before = QImage(200, 100, QImage.Format.Format_RGB32)
    before.fill(Qt.GlobalColor.black)
    after = QImage(200, 100, QImage.Format.Format_RGB32)
    after.fill(Qt.GlobalColor.white)
    boxes = []
    added, removed = [], []
    pane = SplitPane(editable_boxes=True, box_provider=lambda: boxes)
    pane.box_added.connect(added.append)
    pane.box_removed.connect(removed.append)
    pane.resize(400, 300)

    pane.set_images(before, after)
    assert pane.mode() == "split" and pane.split() == 0.5
    pane.set_split(0.25)
    assert pane.split() == 0.25
    pane.set_split(3.0)
    assert pane.split() == 1.0
    pane.set_split(-1.0)
    assert pane.split() == 0.0

    # 单图模式才能拖框；split 模式拖的是分隔线
    pane.set_images(before, None)
    assert pane.mode() == "before"
    pane.show()
    _pump(qapp, 0.03)
    rect = pane.image_rect()
    p0 = QPointF(rect.left() + rect.width() * 0.2,
                 rect.top() + rect.height() * 0.2)
    p1 = QPointF(rect.left() + rect.width() * 0.6,
                 rect.top() + rect.height() * 0.6)

    def send(kind, pos, button=Qt.MouseButton.LeftButton, buttons=None):
        if buttons is None:
            buttons = (Qt.MouseButton.LeftButton if kind != "release"
                       else Qt.MouseButton.NoButton)
        types = {"press": QMouseEvent.Type.MouseButtonPress,
                 "move": QMouseEvent.Type.MouseMove,
                 "release": QMouseEvent.Type.MouseButtonRelease}
        ev = QMouseEvent(types[kind], pos, pane.mapToGlobal(pos.toPoint()),
                         button, buttons, Qt.KeyboardModifier.NoModifier)
        qapp.sendEvent(pane, ev)

    send("press", p0)
    send("move", p1)
    send("release", p1)
    assert len(added) == 1
    x0, y0, x1, y1 = added[0]
    assert abs(x0 - 0.2) < 0.05 and abs(y0 - 0.2) < 0.05
    assert abs(x1 - 0.6) < 0.05 and abs(y1 - 0.6) < 0.05

    boxes.append(added[0])
    mid = QPointF((p0.x() + p1.x()) / 2, (p0.y() + p1.y()) / 2)
    send("press", mid, Qt.MouseButton.RightButton, Qt.MouseButton.RightButton)
    send("release", mid, Qt.MouseButton.RightButton)
    assert removed == [0]

    pane.set_mode("after")          # 还没有结果图，回落到原图
    assert pane.mode() == "before"
    pane.set_images(before, after)
    pane.set_mode("after")
    assert pane.mode() == "after"
    pane.set_mode("split")
    assert pane.mode() == "split"
    pane.set_mode("bogus")
    assert pane.mode() == "before"
    pane.close()


def test_watermark_page_result_compare_and_cancel(qapp, tmp_path, monkeypatch):
    import threading
    from PIL import Image
    import app.ui.pages.watermark as wm_page

    src = tmp_path / "photo.png"
    Image.new("RGB", (120, 90), (200, 180, 60)).save(src)
    out = tmp_path / "_去水印" / "photo_去水印.png"
    out.parent.mkdir(parents=True)
    Image.new("RGB", (120, 90), (240, 240, 240)).save(out)

    def fake_run_light(photos, out_dir=None, subdir=True, **kwargs):
        return {"done": 1, "skipped": 0, "failed": [], "clean": 1,
                "results": [(str(photos[0]), "clean", "ok")]}

    monkeypatch.setattr(wm_page.wm_svc, "run_light", fake_run_light)
    monkeypatch.setattr(wm_page.wm_svc, "output_path_of",
                        lambda path, subdir=True: str(out))
    win = _new_window(qapp, tmp_path, monkeypatch, start_page="watermark")
    try:
        page = win.watermark_page
        page.set_photo(str(src))
        _pump(qapp, 0.05)
        assert page.canvas.mode() == "before"
        assert page.seg_view.isHidden()

        page.start_once()
        end = time.time() + 3
        while time.time() < end and (page.busy or page._after_path is None):
            _pump(qapp, 0.02)
        assert page.busy is False
        assert page._after_path == out
        assert page.canvas.mode() == "split"
        assert page.seg_view.value() == "split"
        assert not page.seg_view.isHidden()
        assert not page.btn_open_out.isHidden()
        assert not page.btn_compare.isHidden()
        assert page.canvas.after_image() is not None

        # 换一张照片后回到原图，对比控件收起
        page.set_photo(str(src))
        _pump(qapp, 0.05)
        assert page._after_path is None
        assert page.canvas.mode() == "before"
        assert page.seg_view.isHidden()

        # 取消：置位 cancel，处理结束后解锁界面
        started = threading.Event()

        def slow(photos, out_dir=None, subdir=True, **kwargs):
            started.set()
            kwargs["cancel"].wait(2)
            return {"done": 0, "skipped": 0, "failed": [], "results": []}

        monkeypatch.setattr(wm_page.wm_svc, "run_light", slow)
        page.start_once()
        assert page.busy and started.wait(1)
        handle = page._handle
        page.cancel_run()
        assert handle.cancel.is_set()
        end = time.time() + 3
        while time.time() < end and page.busy:
            _pump(qapp, 0.02)
        assert page.busy is False and page._after_path is None
    finally:
        _close_window(win, qapp)


def test_scan_page_validate_adv_and_preset(qapp, tmp_path, monkeypatch):
    import app.ui.dialogs as dialogs
    win = _new_window(qapp, tmp_path, monkeypatch, start_page="scan")
    try:
        scan = win.scan_page
        folder = tmp_path / "photos"
        folder.mkdir()
        scan.path_card.set_text(str(folder))
        scan._validate_path()
        assert scan.path_card.edit.property("state") == "ok"
        assert scan.path_card.hint_label.property("tone") == "green"

        scan.path_card.set_text(str(tmp_path / "missing"))
        scan._validate_path()
        assert scan.path_card.edit.property("state") == "bad"
        assert scan.path_card.hint_label.property("tone") == "red"

        scan.path_card.set_text("")
        scan._validate_path()
        assert scan.path_card.edit.property("state") == ""

        # 高级选项默认折叠；填了值后显示「已设 N 项」
        assert scan.adv_body.isHidden()
        scan._toggle_adv()
        assert not scan.adv_body.isHidden()
        assert scan.btn_adv.text() == "收起选项"
        scan.ncc_edit.setText("0.93")
        scan.exclude_edit.setText("缓存")
        assert scan.adv_summary.text() == "已设 2 项"
        assert scan.adv_summary.property("tone") == "accent"
        scan._toggle_adv()
        assert scan.adv_body.isHidden()
        assert scan.btn_adv.text() == "高级选项"

        # 保存方案把当前目录一起存下来；载入时恢复路径并重新校验
        scan.path_card.set_text(str(folder))
        monkeypatch.setattr(dialogs, "prompt", lambda *a, **k: "测试方案")
        scan.save_preset()
        presets = scan.settings.get("scan_presets", {})
        assert presets["测试方案"]["path"] == str(folder)
        assert presets["测试方案"]["img_ncc"] == "0.93"
        scan.path_card.set_text("")
        scan.apply_preset("测试方案")
        assert scan.path_card.text() == str(folder)
        assert scan.path_card.edit.property("state") == "ok"
    finally:
        _close_window(win, qapp)


def test_logs_page_filter_and_copy(qapp, tmp_path, monkeypatch):
    win = _new_window(qapp, tmp_path, monkeypatch, start_page="logs")
    try:
        logs = win.log_page
        base = logs._lines          # 启动过程可能已有日志，按增量断言
        logs.add("扫描完成 3 组", "ok")
        logs.add("有一张照片读不出来", "warn")
        logs.add("清理失败", "err")
        _pump(qapp, 0.05)
        assert logs._lines == base + 3

        logs._set_filter("err")
        assert logs._lines == 1
        assert "清理失败" in logs.view.toPlainText()
        assert "扫描完成" not in logs.view.toPlainText()
        logs.copy_all()
        clip = QApplication.instance().clipboard().text()
        assert "清理失败" in clip and "扫描完成" not in clip

        logs._set_filter("all")
        assert logs._lines == base + 3
        logs.clear()
        assert logs._entries == [] and logs._lines == 0
    finally:
        _close_window(win, qapp)


def test_results_footer_compact(qapp, tmp_path, monkeypatch):
    win = _new_window(qapp, tmp_path, monkeypatch, start_page="results")
    try:
        rp = win.results_page
        # 底栏只保留四个主操作，次要操作收进「更多」菜单
        assert rp.btn_delete.property("kind") == "danger"
        for name in ("btn_pick", "btn_clear", "btn_more", "btn_delete"):
            assert getattr(rp, name).parent() is not None
        for name in ("btn_undo_clean", "btn_pick_all", "btn_hardlink"):
            assert getattr(rp, name).parent() is None
            assert not getattr(rp, name).isEnabled()
    finally:
        _close_window(win, qapp)


def test_sidebar_collapse_and_expand(qapp, tmp_path, monkeypatch):
    win = _new_window(qapp, tmp_path, monkeypatch, start_page="scan")
    try:
        # 默认以 68px 极简图标轨启动
        assert win.sidebar.width() == 68
        assert win.nav["watermark"].text() == ""
        assert win.nav["watermark"].toolTip() == "照片去水印"
        win.resize(1280, 820)
        win.set_sidebar_collapsed(False)
        assert win.sidebar.width() == 232
        assert win.nav["watermark"].text() == "照片去水印"
        assert win.nav["watermark"].toolTip() == ""
        win.set_sidebar_collapsed(True)
        assert win.sidebar.width() == 68
        # 窄屏进入去水印页自动收起侧栏
        win.set_sidebar_collapsed(False)
        win.resize(1020, 680)
        win.show_page("watermark")
        assert win.sidebar.width() == 68
    finally:
        _close_window(win, qapp)


def test_watermark_mask_and_method_passthrough(qapp, tmp_path, monkeypatch):
    import numpy as np
    from PIL import Image
    import dedup_watermark as wm
    from app.services import watermark as wm_svc

    # 1. 画笔掩膜补图（擦除物体模式）：掩膜外像素逐字节不变，掩膜内被补平
    rgb = np.full((64, 64, 3), 120, dtype=np.uint8)
    rgb[20:30, 20:30] = (255, 0, 0)
    mask = np.zeros((64, 64), dtype=bool)
    mask[20:30, 20:30] = True
    fixed = wm.inpaint_mask(rgb, mask, method="smooth", mode="erase")
    assert np.array_equal(fixed[~mask], rgb[~mask])
    assert not np.array_equal(fixed[mask], rgb[mask])

    # 1b. 画笔掩膜保字反解模式：绝不把文档红块当物体擦糊，掩膜外 0 改动
    fixed_doc = wm.inpaint_mask(rgb, mask, method="auto", mode="unblend")
    assert np.array_equal(fixed_doc[~mask], rgb[~mask])

    # 2. detect_light_preview 结构稳定
    info = wm.detect_light_preview(rgb)
    assert set(info) >= {"mask", "boxes", "tint", "source", "ratio", "found"}
    assert info["mask"].shape == (64, 64)

    # 3. run_light_boxes 将 method 透传到 batch_remove_light_boxes
    captured = {}

    def fake_boxes(paths, boxes, **kwargs):
        captured.update(kwargs)
        return {"done": 0, "skipped": 0, "failed": [], "total": len(paths),
                "results": [], "clean": 0, "partial": 0, "unchanged": 0,
                "rejected": 0}

    monkeypatch.setattr(wm, "batch_remove_light_boxes", fake_boxes)
    wm_svc.run_light_boxes([tmp_path / "a.png"], [(0.1, 0.1, 0.3, 0.3)],
                           method="patchmatch")
    assert captured.get("method") == "patchmatch"

    # 4. 换图默认清空旧框；开启 keep_boxes 后保留旧框；多图队列显示正常
    p1 = tmp_path / "one.png"
    p2 = tmp_path / "two.png"
    Image.new("RGB", (80, 60), (200, 200, 200)).save(p1)
    Image.new("RGB", (80, 60), (180, 210, 220)).save(p2)
    win = _new_window(qapp, tmp_path, monkeypatch, start_page="watermark")
    try:
        page = win.watermark_page
        page.set_photo(str(p1))
        page.add_box((0.1, 0.1, 0.4, 0.4))
        assert len(page.boxes) == 1
        page.set_photo(str(p2))
        assert len(page.boxes) == 0

        page.sw_keep_boxes.setChecked(True)
        page.add_box((0.2, 0.2, 0.5, 0.5))
        page.set_photo(str(p1))
        assert len(page.boxes) == 1

        page.set_photos([str(p1), str(p2)])
        assert not page.queue_bar.isHidden()
        assert len(page._queue) == 2
        page._clear_queue()
        assert page.queue_bar.isHidden()
    finally:
        _close_window(win, qapp)


def test_split_pane_brush_mask_export(qapp):
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QImage, QMouseEvent
    from app.ui.imageview import SplitPane

    img = QImage(160, 120, QImage.Format.Format_RGB32)
    img.fill(Qt.GlobalColor.white)
    pane = SplitPane()
    pane.resize(320, 240)
    pane.set_before(img)
    pane.set_tool("brush")
    pane.set_brush_size(24)
    pane.show()
    _pump(qapp, 0.03)
    rect = pane.image_rect()
    p0 = QPointF(rect.center().x() - 20, rect.center().y())
    p1 = QPointF(rect.center().x() + 20, rect.center().y())

    for kind, pos, buttons in (
        (QMouseEvent.Type.MouseButtonPress, p0, Qt.MouseButton.LeftButton),
        (QMouseEvent.Type.MouseMove, p1, Qt.MouseButton.LeftButton),
        (QMouseEvent.Type.MouseButtonRelease, p1, Qt.MouseButton.NoButton),
    ):
        ev = QMouseEvent(kind, pos, pane.mapToGlobal(pos.toPoint()),
                         Qt.MouseButton.LeftButton, buttons,
                         Qt.KeyboardModifier.NoModifier)
        qapp.sendEvent(pane, ev)

    assert pane.has_mask()
    mask = pane.export_mask_bool()
    assert mask is not None and mask.shape == (120, 160) and mask.any()
    pane.clear_mask()
    assert not pane.has_mask()
    assert pane.export_mask_bool() is None
    pane.close()
