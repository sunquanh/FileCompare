"""后台任务：工作线程跑阻塞逻辑，结果通过 Qt 信号回到主线程。

旧 Tk 界面靠一个 queue + after 轮询；Qt 的信号槽天然跨线程排队（QueuedConnection），
这里只包一层，统一异常兜底、日志与取消标记。
"""
from __future__ import annotations

import threading
import traceback
from typing import Callable

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

from .runtime import write_crash_log


class _Relay(QObject):
    """住在主线程的信号中转站；工作线程 emit 会自动排队到主线程执行。"""

    ok = Signal(object)
    error = Signal(object)
    progress = Signal(object)


class TaskHandle:
    """一次后台任务的句柄：可查询是否结束，也可用作取消标记。"""

    def __init__(self):
        self.cancel = threading.Event()
        self.done = False
        self.progress = None  # 由 TaskRunner 注入：工作线程里调用把进度排队回主线程

    def report(self, payload) -> None:
        """从工作线程上报进度（没订阅进度时是空操作）。"""
        cb = self.progress
        if cb is None:
            return
        try:
            cb(payload)
        except RuntimeError:
            pass  # 中转站已销毁（窗口关闭）


class TaskRunner(QObject):
    """应用级任务提交器：保证回调在主线程执行，异常不吞掉。"""

    def __init__(self, parent=None, log: Callable[[str, str], None] | None = None):
        super().__init__(parent)
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(max(4, min(8, (self.pool.maxThreadCount() or 4))))
        self._log = log
        self._live: set[TaskHandle] = set()

    def submit(self, fn: Callable[[TaskHandle], object],
               on_ok: Callable[[object], None] | None = None,
               on_err: Callable[[BaseException, str], None] | None = None,
               on_progress: Callable[[object], None] | None = None,
               name: str = "task") -> TaskHandle:
        handle = TaskHandle()
        relay = _Relay(self)
        self._live.add(handle)

        def finish():
            handle.done = True
            self._live.discard(handle)
            relay.deleteLater()

        def _ok(result):
            try:
                if on_ok is not None:
                    on_ok(result)
            except Exception as exc:  # 界面回调出错不能连累线程池
                tb = traceback.format_exc()
                write_crash_log(f"界面回调失败（{name}）\n{tb}")
                if self._log is not None:
                    self._log("内部错误：" + str(exc), "err")
            finally:
                finish()

        def _err(payload):
            exc, tb = payload
            write_crash_log(f"后台任务失败（{name}）\n{tb}")
            try:
                if on_err is not None:
                    on_err(exc, tb)
                elif self._log is not None:
                    self._log(f"任务失败：{exc}", "err")
            except Exception:
                write_crash_log(traceback.format_exc())
            finally:
                finish()

        relay.ok.connect(_ok)
        relay.error.connect(_err)
        if on_progress is not None:
            relay.progress.connect(on_progress)
            handle.progress = relay.progress.emit

        runner = _Fn(fn, handle, relay)
        self.pool.start(runner)
        return handle

    def shutdown(self, wait_ms: int = 1500) -> None:
        for handle in list(self._live):
            handle.cancel.set()
        self.pool.clear()
        self.pool.waitForDone(wait_ms)


class _Fn(QRunnable):
    def __init__(self, fn, handle: TaskHandle, relay: _Relay):
        super().__init__()
        self.fn = fn
        self.handle = handle
        self.relay = relay
        self.setAutoDelete(True)

    def run(self):
        try:
            result = self.fn(self.handle)
        except BaseException as exc:  # noqa: BLE001 - 含 SystemExit 都要报给界面
            try:
                self.relay.error.emit((exc, traceback.format_exc()))
            except RuntimeError:
                pass
            return
        try:
            self.relay.ok.emit(result)
        except RuntimeError:
            pass  # 窗口已关闭，中转站被销毁
