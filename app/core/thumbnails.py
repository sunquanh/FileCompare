"""缩略图服务：后台线程解码，主线程拿 QImage，带容量上限的缓存。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from PySide6.QtCore import QObject, Signal, Slot
from PySide6.QtGui import QImage

from dedup_core import make_thumbnail


def pil_to_qimage(pil) -> QImage | None:
    """PIL Image(RGB/RGBA) → QImage（脱离原缓冲区，线程安全）。"""
    if pil is None:
        return None
    try:
        if pil.mode == "RGBA":
            data = pil.tobytes("raw", "RGBA")
            img = QImage(data, pil.width, pil.height, pil.width * 4,
                         QImage.Format.Format_RGBA8888)
        else:
            rgb = pil.convert("RGB")
            data = rgb.tobytes("raw", "RGB")
            img = QImage(data, rgb.width, rgb.height, rgb.width * 3,
                         QImage.Format.Format_RGB888)
        return img.copy()
    except Exception:
        return None


class ThumbnailService(QObject):
    """同一张图只解码一次；多个卡片等同一张缩略图时共享一次请求。"""

    ready = Signal(str, object)   # key, QImage | None（工作线程 emit，主线程收）

    def __init__(self, parent=None, workers: int = 4, max_cache: int = 1500):
        super().__init__(parent)
        self._pool = ThreadPoolExecutor(max_workers=workers,
                                        thread_name_prefix="thumb")
        self._cache: dict[str, QImage] = {}
        self._failed: set[str] = set()
        self._pending: set[str] = set()
        self._waiters: dict[str, list] = {}
        self._max_cache = max_cache
        self._stopped = False
        self.ready.connect(self._deliver)

    @staticmethod
    def make_key(path, mtime, box) -> str:
        return f"{path}|{int(mtime)}|{int(box[0])}x{int(box[1])}"

    def cached(self, path, mtime, box):
        return self._cache.get(self.make_key(path, mtime, box))

    def request(self, path, mtime, box, callback) -> None:
        if self._stopped:
            callback(None)
            return
        key = self.make_key(path, mtime, box)
        hit = self._cache.get(key)
        if hit is not None:
            callback(hit)
            return
        if key in self._failed:
            callback(None)
            return
        self._waiters.setdefault(key, []).append(callback)
        if key in self._pending:
            return
        self._pending.add(key)
        try:
            self._pool.submit(self._work, key, str(path), (int(box[0]), int(box[1])))
        except RuntimeError:
            self._pending.discard(key)
            self._failed.add(key)
            for cb in self._waiters.pop(key, []):
                cb(None)

    def _work(self, key: str, path: str, box) -> None:
        try:
            pil = make_thumbnail(path, box)
        except Exception:
            pil = None
        img = pil_to_qimage(pil)
        try:
            self.ready.emit(key, img)
        except RuntimeError:
            pass

    @Slot(str, object)
    def _deliver(self, key: str, img) -> None:
        self._pending.discard(key)
        callbacks = self._waiters.pop(key, [])
        if img is None:
            self._failed.add(key)
            for cb in callbacks:
                try:
                    cb(None)
                except Exception:
                    pass
            return
        self._cache[key] = img
        if len(self._cache) > self._max_cache:
            for old in list(self._cache.keys())[: max(1, self._max_cache // 6)]:
                self._cache.pop(old, None)
        for cb in callbacks:
            try:
                cb(img)
            except Exception:
                pass

    def clear(self) -> None:
        self._cache.clear()
        self._failed.clear()

    def stop(self) -> None:
        self._stopped = True
        try:
            self._pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
