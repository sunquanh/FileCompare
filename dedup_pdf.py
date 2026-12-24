# -*- coding: utf-8 -*-
"""PDF 文档去水印与离线隐私脱敏（基于 pymupdf，本地零上传）。

提供两类高频办公能力：
1. PDF 去水印：逐页渲染为 RGB → 复用 dedup_watermark.clean_light_watermark
   做保字反解 → 重新合成干净 PDF（原文件不动）。
2. PDF 物理脱敏：通过正则自动识别手机号、身份证号、邮箱、银行卡号、IPv4，
   使用 PyMuPDF 的 redaction 机制从 PDF 底层永久移除敏感文本（无法复制还原）。
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import pymupdf as _fitz
except Exception:  # pragma: no cover
    _fitz = None

# 常见中文与技术场景敏感信息正则
PII_PATTERNS: dict[str, tuple[str, re.Pattern[str]]] = {
    "phone": ("手机号", re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")),
    "id_card": (
        "身份证号",
        re.compile(r"(?<!\d)[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])"
                   r"(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)"),
    ),
    "email": (
        "邮箱",
        re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    ),
    "bank_card": (
        "银行卡号",
        re.compile(r"(?<!\d)[3-6]\d{15,18}(?!\d)"),
    ),
    "ip": (
        "IP 地址",
        re.compile(
            r"(?<!\d)(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}"
            r"(?:25[0-5]|2[0-4]\d|1?\d?\d)(?!\d)"
        ),
    ),
}


def available() -> bool:
    """是否已安装 pymupdf。"""
    return _fitz is not None


def _require_fitz():
    if _fitz is None:
        raise RuntimeError("未安装 pymupdf，PDF 功能不可用")
    return _fitz


def pdf_page_count(path) -> int:
    """返回 PDF 总页数。"""
    fitz = _require_fitz()
    with fitz.open(str(path)) as doc:
        return int(len(doc))


def render_pdf_page(path, page_index: int = 0, dpi: int = 150) -> np.ndarray:
    """将 PDF 指定页渲染为 uint8 RGB numpy 数组。"""
    fitz = _require_fitz()
    scale = max(0.5, float(dpi) / 72.0)
    with fitz.open(str(path)) as doc:
        if page_index < 0 or page_index >= len(doc):
            raise IndexError(f"页码越界：{page_index}（共 {len(doc)} 页）")
        page = doc[page_index]
        pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, pix.n
        )
        return np.array(arr[:, :, :3], dtype=np.uint8, copy=True)


def output_pdf_path(src, suffix: str = "_去水印", subdir: bool = True) -> Path:
    """生成 PDF 输出路径，绝不覆盖原文件。"""
    p = Path(src)
    folder = (p.parent / "_去水印") if subdir else p.parent
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{p.stem}{suffix}.pdf"


def remove_pdf_watermark(
    src,
    dst=None,
    dpi: int = 150,
    subdir: bool = True,
    cancel=None,
    on_progress=None,
) -> dict:
    """逐页渲染 PDF、执行保字浅色水印反解并输出新 PDF。"""
    fitz = _require_fitz()
    import dedup_watermark as wm

    src = Path(src)
    target = Path(dst) if dst else output_pdf_path(src, "_去水印", subdir=subdir)
    target.parent.mkdir(parents=True, exist_ok=True)

    scale = max(0.5, float(dpi) / 72.0)
    changed_pages = 0
    with fitz.open(str(src)) as src_doc, fitz.open() as out_doc:
        total = len(src_doc)
        for i in range(total):
            if cancel is not None and cancel.is_set():
                return {
                    "done": 0,
                    "cancelled": True,
                    "pages": total,
                    "changed_pages": changed_pages,
                    "output": None,
                }
            page = src_doc[i]
            rect = page.rect
            pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
            rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                pix.height, pix.width, pix.n
            )[:, :, :3].copy()
            res = wm.clean_light_watermark(rgb)
            fixed = res[0] if isinstance(res, tuple) else res
            if fixed is None or fixed.shape != rgb.shape:
                fixed = rgb
            elif not np.array_equal(fixed, rgb):
                changed_pages += 1

            # 使用 PNG 无损内嵌保证文字锐利度
            import io
            buf = io.BytesIO()
            Image.fromarray(fixed, "RGB").save(buf, format="PNG", optimize=True)
            new_page = out_doc.new_page(width=rect.width, height=rect.height)
            new_page.insert_image(new_page.rect, stream=buf.getvalue())
            if on_progress is not None:
                on_progress(i + 1, total, f"第 {i + 1}/{total} 页")
        out_doc.save(str(target), deflate=True)
    return {
        "done": 1,
        "cancelled": False,
        "pages": total,
        "changed_pages": changed_pages,
        "output": str(target),
    }


def detect_pdf_pii(path, kinds: list[str] | None = None) -> dict:
    """扫描 PDF 文本层中的敏感信息，返回统计与命中样例（仅本地）。"""
    fitz = _require_fitz()
    active = kinds or list(PII_PATTERNS.keys())
    counts: dict[str, int] = {}
    samples: list[tuple[int, str, str]] = []
    with fitz.open(str(path)) as doc:
        pages = len(doc)
        for i in range(pages):
            text = doc[i].get_text("text") or ""
            for k in active:
                if k not in PII_PATTERNS:
                    continue
                label, pat = PII_PATTERNS[k]
                hits = pat.findall(text)
                if not hits:
                    continue
                counts[k] = counts.get(k, 0) + len(hits)
                if len(samples) < 20:
                    for h in hits[:3]:
                        samples.append((i + 1, label, h))
                        if len(samples) >= 20:
                            break
    return {
        "pages": pages,
        "total_hits": sum(counts.values()),
        "counts": counts,
        "samples": samples,
    }


def redact_pdf_pii(
    src,
    dst=None,
    kinds: list[str] | None = None,
    subdir: bool = True,
    fill_color: tuple[float, float, float] = (0.08, 0.08, 0.1),
    on_progress=None,
) -> dict:
    """对 PDF 中的敏感信息执行物理脱敏（底层文本彻底清除并涂黑）。"""
    fitz = _require_fitz()
    src = Path(src)
    active = kinds or list(PII_PATTERNS.keys())
    target = Path(dst) if dst else output_pdf_path(src, "_已脱敏", subdir=subdir)
    target.parent.mkdir(parents=True, exist_ok=True)

    total_redacted = 0
    counts: dict[str, int] = {}
    with fitz.open(str(src)) as doc:
        total = len(doc)
        for i in range(total):
            page = doc[i]
            text = page.get_text("text") or ""
            page_hits = 0
            seen: set[str] = set()
            for k in active:
                if k not in PII_PATTERNS:
                    continue
                _label, pat = PII_PATTERNS[k]
                for match in pat.findall(text):
                    if match in seen:
                        continue
                    seen.add(match)
                    rects = page.search_for(match)
                    if not rects:
                        continue
                    for r in rects:
                        page.add_redact_annot(r, fill=fill_color)
                        page_hits += 1
                        total_redacted += 1
                        counts[k] = counts.get(k, 0) + 1
            if page_hits:
                page.apply_redactions()
            if on_progress is not None:
                on_progress(i + 1, total, f"第 {i + 1}/{total} 页")
        doc.save(str(target), garbage=4, deflate=True)
    return {
        "done": 1,
        "pages": total,
        "redacted": total_redacted,
        "counts": counts,
        "output": str(target),
    }
