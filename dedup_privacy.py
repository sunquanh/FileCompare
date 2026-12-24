# -*- coding: utf-8 -*-
"""图片/截图离线隐私打码模块（纯 numpy + Pillow，零联网、零新依赖）。

支持三种常见脱敏效果：
- mosaic：像素块马赛克（车牌、文字、地址首选）
- blur：强高斯模糊（人脸、背景敏感区）
- solid：纯色实心遮盖（密码、Token、身份证号）

所有方法严格保证掩膜/选框之外的像素一个都不动。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def _apply_effect(arr: np.ndarray, effect: str = "mosaic",
                  strength: int = 16) -> np.ndarray:
    """对整张 RGB 数组生成指定脱敏效果副本。"""
    h, w = arr.shape[:2]
    eff = str(effect or "mosaic").lower()
    if eff == "solid":
        return np.full_like(arr, 18, dtype=np.uint8)
    if eff == "blur":
        radius = max(4, min(40, int(strength)))
        im = Image.fromarray(arr, "RGB").filter(ImageFilter.GaussianBlur(radius))
        return np.asarray(im, dtype=np.uint8).copy()
    # 默认 mosaic 马赛克
    block = max(6, min(64, int(strength)))
    small_w = max(1, w // block)
    small_h = max(1, h // block)
    im = Image.fromarray(arr, "RGB").resize(
        (small_w, small_h), Image.Resampling.BILINEAR
    ).resize((w, h), Image.Resampling.NEAREST)
    return np.asarray(im, dtype=np.uint8).copy()


def redact_image_mask(rgb: np.ndarray, mask: np.ndarray,
                      effect: str = "mosaic",
                      strength: int = 16) -> np.ndarray:
    """按布尔掩膜对图片区域进行隐私打码，掩膜外像素逐字节不变。"""
    out = np.array(rgb, dtype=np.uint8, copy=True)
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return out
    if m.shape != out.shape[:2]:
        raise ValueError(f"掩膜尺寸 {m.shape} 与图片尺寸 {out.shape[:2]} 不一致")
    redacted = _apply_effect(out, effect=effect, strength=strength)
    return np.where(m[..., None], redacted, out).astype(np.uint8)


def redact_image_boxes(rgb: np.ndarray, boxes: list[tuple],
                       effect: str = "mosaic",
                       strength: int = 16) -> np.ndarray:
    """按归一化矩形框 [(x0, y0, x1, y1), ...] 进行隐私打码。"""
    out = np.array(rgb, dtype=np.uint8, copy=True)
    if not boxes:
        return out
    h, w = out.shape[:2]
    mask = np.zeros((h, w), dtype=bool)
    for b in boxes:
        x0, y0, x1, y1 = (float(v) for v in b)
        px0 = max(0, min(w - 1, int(round(min(x0, x1) * w))))
        py0 = max(0, min(h - 1, int(round(min(y0, y1) * h))))
        px1 = max(px0 + 1, min(w, int(round(max(x0, x1) * w))))
        py1 = max(py0 + 1, min(h, int(round(max(y0, y1) * h))))
        mask[py0:py1, px0:px1] = True
    return redact_image_mask(out, mask, effect=effect, strength=strength)


def redact_image_file(src, mask=None, boxes=None, dst=None,
                      effect: str = "mosaic", strength: int = 16,
                      subdir: bool = True, strip_gps: bool = True,
                      quality: int = 95) -> Path:
    """读取图片打码并另存新文件（原图不动，默认抹除 GPS）。"""
    import dedup_watermark as wm

    src = Path(src)
    arr, alpha, meta = wm._open_for_edit(src)
    if mask is not None and np.any(mask):
        m = np.asarray(mask, dtype=bool)
        if m.shape != arr.shape[:2]:
            pil_m = Image.fromarray(m.astype(np.uint8) * 255, "L").resize(
                (arr.shape[1], arr.shape[0]), Image.Resampling.NEAREST
            )
            m = np.asarray(pil_m) > 127
        fixed = redact_image_mask(arr, m, effect=effect, strength=strength)
    elif boxes:
        fixed = redact_image_boxes(arr, boxes, effect=effect, strength=strength)
    else:
        fixed = arr
    if dst is None:
        folder = wm.target_dir(src, None, subdir)
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{src.stem}_已脱敏{src.suffix}"
    else:
        target = Path(dst)
        target.parent.mkdir(parents=True, exist_ok=True)
    wm._save_result(Image.fromarray(fixed, "RGB"), target, quality, meta,
                    alpha=alpha, strip_gps=strip_gps)
    return target
