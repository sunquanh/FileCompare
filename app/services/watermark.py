"""照片去水印服务：把界面参数翻译成去水印引擎调用。

界面不直接 import 去水印各模块，换引擎/加档位只改这里。
"""
from __future__ import annotations

import os
from pathlib import Path

import dedup_pdf as wpdf
import dedup_privacy as wpriv
import dedup_watermark as wmark
import dedup_watermark_lama as wlama
import dedup_watermark_template as wtpl


def pdf_available() -> bool:
    return wpdf.available()


def pdf_page_count(path) -> int:
    return wpdf.pdf_page_count(path)


def render_pdf_page(path, page_index: int = 0, dpi: int = 150):
    return wpdf.render_pdf_page(path, page_index=page_index, dpi=dpi)


def run_pdf_watermark(path, dpi: int = 150, subdir: bool = True,
                      cancel=None, on_progress=None) -> dict:
    try:
        return wpdf.remove_pdf_watermark(
            path, dpi=dpi, subdir=subdir, cancel=cancel,
            on_progress=on_progress)
    except Exception as exc:
        return {"done": 0, "error": str(exc), "output": None}


def detect_pdf_pii(path) -> dict:
    return wpdf.detect_pdf_pii(path)


def run_pdf_redact(path, subdir: bool = True, on_progress=None) -> dict:
    try:
        return wpdf.redact_pdf_pii(
            path, subdir=subdir, on_progress=on_progress)
    except Exception as exc:
        return {"done": 0, "error": str(exc), "output": None}


def run_privacy_redact(path, mask=None, boxes=None, effect: str = "mosaic",
                       strength: int = 16, subdir: bool = True,
                       strip_gps: bool = True) -> dict:
    try:
        out = wpriv.redact_image_file(
            path, mask=mask, boxes=boxes, effect=effect, strength=strength,
            subdir=subdir, strip_gps=strip_gps)
        return {"done": 1, "output": str(out), "failed": []}
    except Exception as exc:
        return {"done": 0, "output": None, "failed": [(str(exc), str(exc))]}


def lama_available() -> bool:
    return wlama.available()


def lama_status() -> str:
    return wlama.status_text()


def warmup_lama() -> None:
    wlama.warmup()


def lama_ready() -> bool:
    """LaMa 会话是否已加载（不触发加载）。"""
    return bool(wlama.ready())


def set_stage_callback(callback) -> None:
    """透传 LaMa 加载/推理阶段回调。"""
    wlama.set_stage_callback(callback)


def method_engine(pick: str, hq_ready: bool) -> str:
    """界面档位 → 补图引擎名（浅色水印一律先反解，这里只决定怎么补）。"""
    if pick == "hq" and hq_ready:
        return "lama"
    if pick == "pm":
        return "patchmatch"
    return "auto"


def run_light(photos, out_dir=None, subdir=True, method="auto",
              strip_gps=False, overwrite=False, learn=False,
              cancel=None, on_progress=None):
    """没框时：整张自动识别 + 反解（含平铺兜底），返回结果字典。"""
    total = len(photos)
    try:
        result = wmark.batch_remove_light(
            photos, out_dir=out_dir, cancel=cancel, on_progress=on_progress,
            subdir=subdir, boxes=None, method=method, strip_gps=strip_gps,
            learn=bool(learn), overwrite=overwrite)
    except Exception as exc:
        result = {"done": 0, "skipped": 0, "total": total,
                  "failed": [(str(exc), str(exc))]}
    if isinstance(result, dict) and result.get("results"):
        report_dir = out_dir or wmark.target_dir(photos[0], None, subdir)
        try:
            result["report"] = str(wmark.write_batch_report(
                result, os.path.join(report_dir, wmark.REPORT_NAME)))
        except Exception as exc:
            result["report_error"] = str(exc)
    return result


def run_light_boxes(photos, boxes, out_dir=None, subdir=True,
                    method="auto", strip_gps=False, overwrite=False,
                    cancel=None, on_progress=None):
    """有框时：只动框里；框里没东西会返回 clean/partial 均为 0 的结果。"""
    total = len(photos)
    try:
        return wmark.batch_remove_light_boxes(
            photos, boxes, out_dir=out_dir, cancel=cancel,
            on_progress=on_progress, subdir=subdir, strip_gps=strip_gps,
            overwrite=overwrite, method=method)
    except Exception as exc:
        return {"done": 0, "skipped": 0, "total": total,
                "failed": [(str(exc), str(exc))]}


def run_mask(photos, mask, out_dir=None, subdir=True, method="auto",
             mode="unblend", strip_gps=False, overwrite=False, cancel=None,
             on_progress=None):
    """按画笔涂抹的自由掩膜修复照片（默认 mode='unblend' 浅色反解保文字）。"""
    total = len(photos)
    try:
        return wmark.batch_remove_mask(
            photos, mask, out_dir=out_dir, method=method, mode=mode,
            subdir=subdir, strip_gps=strip_gps, overwrite=overwrite,
            cancel=cancel, on_progress=on_progress)
    except Exception as exc:
        return {"done": 0, "skipped": 0, "total": total,
                "failed": [(str(exc), str(exc))]}


def detect_preview(path, sens: float = 0.0) -> dict:
    """加载单张照片并运行轻量水印检测预览，不写入任何文件。"""
    arr, _alpha, _meta = wmark._open_for_edit(path)
    return wmark.detect_light_preview(arr, sens=sens)


def run_tiled(photos, out_dir=None, subdir=True, strip_gps=False,
              cancel=None, on_progress=None):
    """平铺水印：不跑检测，逐张估周期后整页重建。"""
    total = len(photos)
    try:
        return wtpl.batch_remove_tiled(
            photos, out_dir=out_dir, cancel=cancel, on_progress=on_progress,
            subdir=subdir, strip_gps=strip_gps)
    except Exception as exc:
        return {"done": 0, "skipped": 0, "total": total,
                "failed": [(str(exc), str(exc))]}


def run_fill(photos, boxes, out_dir=None, subdir=True, method="auto",
             strip_gps=False, cancel=None, on_progress=None):
    """整块补图（不认浅色）：深色/不透明水印走这条。"""
    total = len(photos)
    try:
        return wmark.batch_remove(
            photos, boxes, out_dir=out_dir, cancel=cancel,
            on_progress=on_progress, method=method, subdir=subdir,
            strip_gps=strip_gps)
    except Exception as exc:
        return {"done": 0, "skipped": 0, "total": total,
                "failed": [(str(exc), str(exc))]}


def output_path_of(src, subdir=True):
    """处理后文件的预期路径；不存在返回 None。"""
    try:
        target = wmark.target_dir(src, None, subdir)
        after = wmark.output_path(src, target, unique=False)
    except Exception:
        return None
    return after if Path(after).is_file() else None


def report_path_of(result: dict, photos, subdir=True):
    return result.get("report") if isinstance(result, dict) else None
