# -*- coding: utf-8 -*-
"""去水印评测基准：一图一真值，一次跑出一张报表。

为什么要有它：这条线此前所有阈值变更都靠临时脚本手测（薄笔画合成图只检出
329 像素、JPEG 蓝天格子 205 像素、屏摄图把黄投成粉，全是现算的），没有可
比较的基线，改完只能说“看起来更好”。这个脚本把“更好”变成几个数：

    err_ratio  框内误差还剩多少（0 = 抹净，1 = 一个像素没动）
    hit        水印掩膜里被真正处理掉的像素占比
    damage     掩膜外（外扩 8 px 之外）被改动的像素占比，越接近 0 越好
    honest     status 说 unchanged 时，输出必须与输入逐像素相同
    fp         干净样本上被改动的像素占比，必须是 0
    sec / MB   单张耗时与峰值内存

用例格式（一个目录一个用例）：

    <case>/input.png    带水印的输入
    <case>/mask.png     水印真值掩膜（255 = 水印像素）
    <case>/clean.png    干净参考（可选；没有就只算 hit/damage/fp）
    <case>/meta.json    {"kind": "doc|photo|screen", "tiled": false,
                         "box": [x0, y0, x1, y1]}   # box 可选，0~1 比例框

带 `box` 的用例会多跑一行 `<case>:box`：走用户拖框那条路（detect_light_in_box
→ reconstruct_light → 整片剖解），指标口径与一键抠完全一致，所以同一条真值上
能直接比“一键抠整页”和“框选整条色带”两条线的 left15 / damage。box 是“用户
拖的那一下”，真实用例里由真值外接框外扩容若干像素模拟，只定框位、不参与处理。

用法：

    python tools/wm_bench.py --make-fixtures bench_cases   # 生成内置样本
    python tools/wm_bench.py bench_cases                   # 跑并打印报表
    python tools/wm_bench.py bench_cases --save bench/last.json
    python tools/wm_bench.py bench_cases --baseline bench/last.json
        # 有基线时逐项比：err_ratio 变差 >10%、damage 变差、fp 非零、
        # hit 掉 >0.02 任一出现就以退出码 1 结束，供提交前把关

内置样本是合成的（白纸文档 / 屏摄 / 照片三类各几张，含干净样本用于假阳性
探测），它们是“可复现的尺子”，不是真实场景的代表；真实样本按上面的目录格式
丢进来即可一起跑。
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
import time
from pathlib import Path

_TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(_TOOLS))
sys.path.insert(0, str(_TOOLS.parent))

import numpy as np  # noqa: E402
from wm_truth import load_mask, manifest_drift  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter, ImageFont  # noqa: E402

import dedup_watermark as wm  # noqa: E402

KINDS = ("doc", "photo", "screen")


# ---------------------------------------------------------------- 样本生成
def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except Exception:  # 老版本 Pillow 没有 size 参数
        return ImageFont.load_default()


def _paper(width, height, seed, base=252):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    tone = base - 4.0 * (x / max(width - 1, 1)) - 2.0 * (y / max(height - 1, 1))
    arr = np.repeat(tone[..., None], 3, axis=2)
    arr += rng.normal(0, 0.8, arr.shape)
    return np.clip(arr, 0, 255).astype(np.uint8)


def _doc(width=900, height=1200, seed=3, lines=18):
    """文档截图：白纸 + 表格线 + 深色正文。"""
    arr = _paper(width, height, seed)
    img = Image.fromarray(arr)
    d = ImageDraw.Draw(img)
    for y in range(90, height - 60, 46):
        d.line([(40, y), (width - 40, y)], fill=(226, 226, 226))
    for x in range(40, width - 40, 150):
        d.line([(x, 90), (x, height - 60)], fill=(232, 232, 232))
    f = _font(17)
    for i in range(lines):
        d.text((50, 100 + i * 46), f"SELECT order_id, amount FROM t{i} WHERE x = {i}",
               fill=(38, 38, 42), font=f)
    return np.asarray(img)


def _photo(width=800, height=600, seed=5, palette="grass"):
    """照片底：渐变 + 噪点（模拟草地/天空这类有纹理的背景）。"""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    t = (x / max(width - 1, 1) + y / max(height - 1, 1)) / 2
    mixes = {"grass": ((70, 96, 52), (128, 154, 86)),
             "sky": ((168, 202, 238), (206, 228, 250)),
             "wall": ((222, 200, 176), (238, 224, 208))}
    a, b = mixes[palette]
    arr = np.stack([a[c] + (b[c] - a[c]) * t for c in range(3)], -1)
    arr = arr + rng.normal(0, 6, arr.shape)
    if palette == "grass":       # 一点草叶纹理，别让背景太光滑
        arr += (8 * np.sin(x / 3.0) * np.sin(y / 5.0))[..., None]
    return np.clip(arr, 0, 255).astype(np.uint8)


def _stamp(img_arr, text, alpha, color, positions, size=64):
    """在图上叠半透明水印，返回 (带水印图, 水印掩膜)。"""
    height, width = img_arr.shape[:2]
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    f = _font(size)
    for x, y in positions:
        d.text((x, y), text, fill=(color[0], color[1], color[2],
                                  int(round(alpha * 255))), font=f)
    base = Image.fromarray(img_arr).convert("RGBA")
    out = Image.alpha_composite(base, layer)
    mask = np.asarray(layer)[..., 3]
    return np.asarray(out.convert("RGB")), mask > 0


def _photo_shadow(width=800, height=600, seed=9, dark_luma=42, grain=9.0):
    """照片底 + 一块深色区（发丝/阴影）+ 草叶纹理。

    白字横跨这块深色区时，一个参考色套不住两边：剩下半边的字还在。实测
    合成白字在平滑底上反解残留 0%，永远进不到白字分支；加这块深色区后
    残留 0.40~0.46，和真照片（88%/158%）同一量级，白字路径才算被真的
    测到。
    """
    rng = np.random.default_rng(seed)
    yy = np.linspace(0, 1, height)[:, None]
    xx = np.linspace(0, 1, width)[None, :]
    arr = np.zeros((height, width, 3), np.float32)
    arr[..., 0] = 66 + 24 * yy
    arr[..., 1] = 92 + 26 * xx
    arr[..., 2] = 54 + 10 * yy
    arr += rng.normal(0, grain, arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    d.rectangle([100, 0, 210, height],
                fill=(dark_luma, dark_luma + 8, dark_luma - 6))
    for _ in range(200):
        x = int(rng.integers(0, width))
        y = int(rng.integers(0, height))
        d.line([(x, y), (x + int(rng.integers(-2, 3)),
                         y + int(rng.integers(-20, -8)))],
               fill=(int(rng.integers(20, 50)), int(rng.integers(28, 58)),
                     int(rng.integers(18, 40))), width=2)
    return np.asarray(img.filter(ImageFilter.GaussianBlur(0.5)))


def _photo_dark(width=800, height=600, seed=13):
    """夜色底：很暗的墙 + 一条更暗的阴影带 + 一点砖缝。

    白字压在这种底上时，字心亮度只有 90 上下，比按固定亮度（130/140）设的
    门还低；这些用例就是用来钉住“亮度门不能按绝对亮度设”的。
    """
    rng = np.random.default_rng(seed)
    yy = np.linspace(0, 1, height)[:, None]
    xx = np.linspace(0, 1, width)[None, :]
    arr = np.zeros((height, width, 3), np.float32)
    arr[..., 0] = 34 + 18 * yy
    arr[..., 1] = 38 + 15 * xx
    arr[..., 2] = 46 + 12 * yy
    arr += rng.normal(0, 4.5, arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 150, width, 210], fill=(21, 23, 29))
    for y in range(20, height, 46):
        d.line([(0, y), (width, y)], fill=(44, 48, 58), width=1)
    return np.asarray(img.filter(ImageFilter.GaussianBlur(0.4)))


def _photo_sky(width=800, height=600, seed=14):
    """淡蓝天：很亮、低色度、几乎没有纹理（只留一层很淡的云）。

    白字与天空的对比度最低（字心只亮 15 级左右），而且天空是平坦的：这条
    用例盯着“平坦处掩膜多让 11 像素”会不会在亮底上补出方块，也盯着门限
    会不会因为整体偏亮而把字漏掉。
    """
    rng = np.random.default_rng(seed)
    yy = np.linspace(0, 1, height)[:, None]
    xx = np.linspace(0, 1, width)[None, :]
    t = (xx + yy) / 2.0
    arr = np.stack([196 + 16 * t, 210 + 14 * t, 228 + 12 * t], -1)
    arr += (5.0 * np.sin(2 * math.pi * (xx * 0.8 + yy * 0.5))
            * np.sin(2 * math.pi * yy * 1.3))[..., None]
    arr += rng.normal(0, 2.6, arr.shape)
    return np.clip(arr, 0, 255).astype(np.uint8)


def _photo_fabric(width=800, height=600, seed=15):
    """浅蓝牛仔布：细密随机布纹 + 一块深浅不匀 + 两道缝线。

    布纹用随机细纹，不用正弦条纹：第一版是正弦织纹（周期 19/32px），整张
    图被当成拍屏摩尔纹，走了陷波那条路，干净底上就改掉 42% 的像素。随机
    细纹的干净底实测一个像素不动。

    衣服是有纹理的底，白字压上去与周围只差十几级；`photo_white_dark`/
    `photo_white_sky` 看亮底暗底，这条看彩色、有纹理的衣服。
    """
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    fine = Image.fromarray(((rng.normal(0, 7.0, (height, width)) + 21) / 42 * 255)
                           .clip(0, 255).astype(np.uint8))
    fine = ((np.asarray(fine.filter(ImageFilter.GaussianBlur(0.6))).astype(np.float32)
             - 128) / 255.0 * 12.6)
    blot = Image.fromarray((rng.normal(0, 60, (height // 8, width // 8)) + 128)
                           .clip(0, 255).astype(np.uint8)).resize((width, height))
    blot = ((np.asarray(blot.filter(ImageFilter.GaussianBlur(3))).astype(np.float32)
             - 128) / 128.0 * 9.0)
    t = x / width * 0.5 + y / height * 0.5
    arr = np.stack([74 + 12 * t + fine + blot,
                    98 + 11 * t + fine + blot,
                    132 + 8 * t + fine + blot], -1)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    d.line([(0, 380), (width, 380)], fill=(50, 68, 96), width=3)
    d.line([(640, 0), (640, height)], fill=(54, 72, 100), width=3)
    return np.asarray(img.filter(ImageFilter.GaussianBlur(0.4)))


def _stamp_white(img_arr, text, alpha, positions, size=48, color=(255, 255, 255),
                 edge=(200, 170, 90)):
    """压半透明白字（真值 = 叠加层的 α），返回 (带字图, 字掩膜)。

    edge 给了就在字往右、往下一像素再压一层偏色（模拟真照片上的色边）：
    检测层靠这圈偏色认出“这里有字”，没有它检测层常常完全找不到，白字
    路径根本进不去。
    """
    height, width = img_arr.shape[:2]
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    f = _font(size)
    a = int(round(alpha * 255))
    for x, y in positions:
        if edge is not None:
            d.text((x + 1, y), text, font=f,
                   fill=(edge[0], edge[1], edge[2], a))
        d.text((x, y), text, font=f, fill=(color[0], color[1], color[2], a))
    base = Image.fromarray(img_arr).convert("RGBA")
    out = Image.alpha_composite(base, layer)
    mask = np.asarray(layer)[..., 3] > 0
    return np.asarray(out.convert("RGB")), mask


def _stamp_band(img_arr, center, length, thick, angle_deg, color, alpha):
    """在图上叠一整条实心斜带（不是笔画），返回 (带水印图, 带掩膜)。

    拍屏页那条淡黄水印是实心带，合成样本也得是带才走得到“整片剖解”那条
    分支；`photo_blue_band` 用同一个生成器造一条蓝色带，专门盯“换了颜色
    还揭不揭得掉、反解里的黄度护栏会不会把它挡住”。
    """
    height, width = img_arr.shape[:2]
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    th = math.radians(angle_deg)
    ux, uy = math.cos(th), math.sin(th)
    nx, ny = -uy, ux
    cx, cy = center
    pts = []
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        pts.append((cx + sx * length / 2.0 * ux + sy * thick / 2.0 * nx,
                    cy + sx * length / 2.0 * uy + sy * thick / 2.0 * ny))
    d.polygon(pts, fill=(color[0], color[1], color[2],
                         int(round(alpha * 255))))
    base = Image.fromarray(img_arr).convert("RGBA")
    out = Image.alpha_composite(base, layer)
    mask = np.asarray(layer)[..., 3] > 0
    return np.asarray(out.convert("RGB")), mask


def _warm_page(width=900, height=1200, seed=3):
    """暖色纸面（无字）：只压 G、B，留纸面渐变与噪点。

    非黄带要走进 `_unblend_band`，得让实测带方向与胜出色系的先验拧着：
    暖纸上的白/灰蓝带，偏离以 −R 为主，而“蓝”先验以 +B 为主。
    """
    arr = _paper(width, height, seed).astype(np.float32)
    arr *= np.array([1.0, 0.95, 0.80], np.float32)
    return np.clip(arr, 0, 255).astype(np.uint8)


def _as_jpeg(arr, quality=55):
    """存一次 JPEG 再读回来：模拟“转发过一次”的图（8×8 块噪声 + 色度下采样）。"""
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as im:
        return np.asarray(im.convert("RGB"))


def _tiled_positions(width, height, step_x, step_y, phase=(30, 26)):
    xs = list(range(phase[0], width, step_x))
    ys = list(range(phase[1], height, step_y))
    return [(x, y) for y in ys for x in xs]


def _screen_transform(arr, seed):
    """屏摄质感：暗角 + 摩尔纹 + 轻微模糊 + 传感器噪声。"""
    rng = np.random.default_rng(seed)
    height, width = arr.shape[:2]
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    cx, cy = width / 2.0, height / 2.0
    r = np.sqrt(((x - cx) / cx) ** 2 + ((y - cy) / cy) ** 2)
    vignette = 1.0 - 0.10 * np.clip(r, 0, 1.4) ** 2
    moire = 5.0 * np.sin(2 * math.pi * (x * 0.22 + y * 0.08))
    out = arr.astype(np.float32) * vignette[..., None] + moire[..., None] * 0.4
    out += rng.normal(0, 2.5, out.shape)
    img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    img = img.filter(ImageFilter.GaussianBlur(0.6))
    return np.asarray(img)


def _mask_box(mask, width, height, pad=20):
    """真值外接框 → 归一化框（外扩 pad，模拟用户手拖那一下）。"""
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    return (max(0, int(cols[0]) - pad) / width,
            max(0, int(rows[0]) - pad) / height,
            min(width, int(cols[-1]) + 1 + pad) / width,
            min(height, int(rows[-1]) + 1 + pad) / height)


def make_fixtures(out_dir):
    """生成内置样本（确定性，可复现）。"""
    out_dir = Path(out_dir)
    cases = []

    def save(name, arr, mask, clean, kind, tiled=False, note="", box=None):
        d = out_dir / name
        d.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr).save(d / "input.png")
        Image.fromarray((mask.astype(np.uint8)) * 255).save(d / "mask.png")
        if clean is not None:
            Image.fromarray(clean).save(d / "clean.png")
        meta = {"kind": kind, "tiled": tiled, "note": note}
        if box is not None:
            meta["box"] = [round(float(v), 6) for v in box]
            meta["box_unit"] = "frac"
        (d / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        cases.append(name)

    # 1. 文档 + 淡黄水印
    clean = _doc(seed=3)
    arr, mask = _stamp(clean, "2023/12/24", 0.30, (252, 248, 196),
                       [(120, 300), (420, 700), (200, 980)], size=58)
    save("doc_yellow", arr, mask, clean, "doc")

    # 2. 文档 + 淡灰水印（空白区）
    clean = _doc(seed=7, lines=6)
    arr, mask = _stamp(clean, "CONFIDENTIAL", 0.25, (228, 228, 228),
                       [(60, 900), (320, 1000)], size=72)
    save("doc_gray", arr, mask, clean, "doc")

    # 3. 文档 + 平铺水印（现在会被 >70% 拒掉那一类）
    clean = _doc(seed=11, lines=10)
    arr, mask = _stamp(clean, "SAMPLE", 0.22, (252, 248, 196),
                       _tiled_positions(900, 1200, 300, 260), size=52)
    save("doc_tiled", arr, mask, clean, "doc", tiled=True,
         note="period=300x260")

    # 4. 屏摄：文档 + 摩尔纹 + 淡黄水印
    # 参考图必须是“同一次屏摄、但没印水印”的那张。早先写成未渲染的原始页
    # 面，光渲染本身的差异就有 8 级，任何完美去水印都不可能降到 1 以下；
    # 而且水印先印在屏摄图上、再被渲染第二遍（seed 还不一样），等于两次
    # 拍摄叠加。现在只在页面上印一次、渲染一次，参考用同一 seed 的渲染。
    page = _doc(seed=13, lines=12)
    clean = _screen_transform(page, 21)
    arr, mask = _stamp(page, "DY2024", 0.30, (252, 248, 196),
                       [(150, 420), (470, 820)], size=64)
    arr = _screen_transform(arr, 21)
    save("screen_yellow", arr, mask, clean, "screen")

    # 5. 照片：草地 + 淡黄水印（旧用例一直失败的那类）
    clean = _photo(seed=5, palette="grass")
    arr, mask = _stamp(clean, "IMG2023", 0.35, (252, 248, 196),
                       [(180, 220), (360, 390)], size=72)
    save("photo_yellow", arr, mask, clean, "photo")

    # 6. 照片：蓝天 + 淡黄水印
    clean = _photo(seed=6, palette="sky")
    arr, mask = _stamp(clean, "2023.12", 0.35, (252, 248, 196),
                       [(220, 180), (400, 350)], size=70)
    save("photo_blue_sky", arr, mask, clean, "photo")

    # 7. 文档 + 淡黄水印，但被 JPEG 压过（转发一次的图基本都是这样）：
    # 8×8 块噪声会把“相对纸面的偏色”抬成网格，检测阈值跟着顶高
    clean = _doc(seed=23, lines=14)
    arr, mask = _stamp(clean, "2023/12/24", 0.30, (252, 248, 196),
                       [(140, 380), (400, 760)], size=58)
    save("doc_jpeg", _as_jpeg(arr), mask, _as_jpeg(clean), "doc",
         note="JPEG q=55 二次压缩")

    # 8. 照片 + 蓝色实心带（框选整条色带的非黄用例）：现在这条“整片剖解”
    #    只验过淡黄带，换了颜色会不会被反解里那条“黄度不得低于背景色”的
    #    护栏挡住，从来没量过。`<case>:box` 那行就是盯这个：揭完之后带内
    #    颜色要回到照片本身，不能留蓝、也不能被抬成另一边。
    #    底图必须是照片（草地）而不是白纸：细尺度去趋势半径 = 框短边/8，
    #    纸面上一整条均匀淡蓝带是被当成低频背景减掉的，只剩两条边，种子
    #    掩膜不到带的一成，整条带根本揭不动（实测白纸上 64px 带只检出 11%、
    #    带内误差 0.97）；照片的草纹理把带抬成真信号，检出覆盖 99%。
    #    框取真值外接框外扩 24px，与真实用例同一口径。
    clean = _photo(width=900, height=1200, seed=5, palette="grass")
    arr, mask = _stamp_band(clean, (450, 600), 780, 64, 18.0,
                            (196, 236, 252), 0.55)
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    band_box = (max(0, int(cols[0]) - 24) / 900.0,
                max(0, int(rows[0]) - 24) / 1200.0,
                min(900, int(cols[-1]) + 25) / 900.0,
                min(1200, int(rows[-1]) + 25) / 1200.0)
    save("photo_blue_band", arr, mask, clean, "photo", box=band_box,
         note="蓝色实心带 α=0.55，框=真值外接框外扩 24px")

    # 9. 暖纸 + 灰蓝实心斜带：非黄带、真的走进“黄度不得低于背景色”那条
    #    护栏的用例。护栏只在 _unblend_band 里，而它只在“量出来的带方向与
    #    胜出色系的先验拧着”（夹角 > 23°）时才接手：暖纸上的灰蓝带正好满
    #    足（带的偏离以 −R 为主，“蓝”先验以 +B 为主）。实测带下背景揭回
    #    (248,236,198)，干净参考 (248,235,198)，带内误差剩 3%；护栏确实跑
    #    了，但没把该揭的颜色钳住。
    #    注意：这条带压在空白纸面上。同一几何下把带压到文字上，投影法会
    #    把墨迹沿 −d 抬成黄色（实测字从 (52,49,44) 变成 (243,208,121)），
    #    那是“墨迹被当成水印”的老问题、与护栏无关，所以真值先取空面带，
    #    把这条分支本身钉住。
    clean = _warm_page(900, 1200, seed=41)
    arr, mask = _stamp_band(clean, (450, 600), 780, 64, 18.0,
                            (200, 205, 212), 0.60)
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    band_box = (max(0, int(cols[0]) - 24) / 900.0,
                max(0, int(rows[0]) - 24) / 1200.0,
                min(900, int(cols[-1]) + 25) / 900.0,
                min(1200, int(rows[-1]) + 25) / 1200.0)
    save("doc_slate_band", arr, mask, clean, "doc", box=band_box,
         note="暖纸上灰蓝实心带 α=0.60，框=真值外接框外扩 24px")

    # 9b. 照片 + 半透明白字：白字路径（按笔画补）的唯一带真值用例。
    #     底色是低色度草（chroma≈40），饱和绿上只有 α≥0.5 才能把色度压到
    #     45 以下，会钉出“只认强白字”的错结论，见 tests/test_white_mark.py。
    #     框取真值外接框外扩 20px，与真实用例同一口径。
    clean = _photo_shadow()
    arr, mask = _stamp_white(clean, "WATERMARK", 0.30, [(120, 300)], size=48)
    save("photo_white_text", arr, mask, clean, "photo",
         box=_mask_box(mask, 800, 600, 20),
         note="半透明白字 α=0.30 横跨深色区（反解残留 40%），框=真值外接框"
              "外扩 20px（需要 LaMa 模型）")

    # 9c. 白字压深色底：字心亮度只有 90 上下，比按绝对亮度设的门（130/140）
    #     还低。这条用来钉“亮度门按当地底色比、不按固定值”这条判据。
    clean = _photo_dark()
    arr, mask = _stamp_white(clean, "WATERMARK", 0.30, [(160, 300)], size=48)
    save("photo_white_dark", arr, mask, clean, "photo",
         box=_mask_box(mask, 800, 600, 20),
         note="深色底（字心亮度约 90）半透明白字 α=0.30；实测框行只解掉"
              "一部分（还剩约 40% 笔画），如实报 partial")

    # 9d. 白字压淡蓝天：亮底、低色度、平坦。对比度只有 15 级左右，最容易
    #     被门限漏掉；平坦区又正好走“掩膜多让出 11 像素”那条路，可以看
    #     亮底上多让会不会补出方块。
    clean = _photo_sky()
    arr, mask = _stamp_white(clean, "WATERMARK", 0.35, [(150, 260)], size=48)
    save("photo_white_sky", arr, mask, clean, "photo",
         box=_mask_box(mask, 800, 600, 20),
         note="淡蓝天上半透明白字 α=0.35（平坦、亮底）；实测反解就干净"
              "（err ≈0.22）")

    # 9e. 白字压牛仔布：彩色、有布纹的衣服。前两个用例一暗一亮，这条把白字
    #     放到中间色调上，看门限会不会因为“字与底色只差十几级”而漏掉。
    clean = _photo_fabric()
    arr, mask = _stamp_white(clean, "WATERMARK", 0.35, [(140, 300)], size=48)
    save("photo_white_fabric", arr, mask, clean, "photo",
         box=_mask_box(mask, 800, 600, 20),
         note="牛仔布上半透明白字 α=0.35（彩色布纹底）；实测框行走白字"
              "笔画补，err 0.27 → 0.07")

    # 13~15. 干净样本（假阳性探测：改动必须是 0）
    clean = _doc(seed=17)
    save("clean_doc", clean, np.zeros(clean.shape[:2], bool), clean, "doc")
    clean = _photo(seed=8, palette="wall")
    save("clean_photo", clean, np.zeros(clean.shape[:2], bool), clean, "photo")
    clean = _screen_transform(_doc(seed=19, lines=8), 23)
    save("clean_screen", clean, np.zeros(clean.shape[:2], bool), clean, "screen")

    print(f"生成 {len(cases)} 个用例 -> {out_dir}")
    for name in cases:
        print(f"  {name}")
    return cases


# ---------------------------------------------------------------- 指标
def _load(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def _peak_mb():
    try:
        import os
        import psutil  # 可能没装

        return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    except Exception:
        return None


def _spread(region):
    """4 邻域膨胀一圈（不跨边界卷绕）。"""
    out = region.copy()
    out[1:] |= region[:-1]
    out[:-1] |= region[1:]
    out[:, 1:] |= region[:, :-1]
    out[:, :-1] |= region[:, 1:]
    return out


def _blob_areas(mask, min_area=50, max_blobs=200, max_steps=600):
    """4 邻域连通块：返回 (块数, 最大面积, 总面积)，只统计 >= min_area 的块。

    只在包围盒里做，块内用逐圈膨胀扩散（纯 numpy，不需要 scipy）；带步数
    上限是为了掩膜里全是碎点时不会把评测拖住——掩膜本身只有画面几个百分点。
    """
    if not mask.any():
        return 0, 0, 0
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    crop = mask[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    todo = crop.copy()
    count = big = total = 0
    while todo.any() and count < max_blobs:
        seed = np.argwhere(todo)[0]
        region = np.zeros_like(crop)
        region[seed[0], seed[1]] = True
        for _ in range(max_steps):
            nxt = _spread(region) & crop
            if np.array_equal(nxt, region):
                break
            region = nxt
        todo &= ~region
        area = int(region.sum())
        if area >= min_area:
            count += 1
            big = max(big, area)
            total += area
    return count, big, total


def _residual_stats(rgb, out, mask):
    """可见残留：还剩几处、每处多强，以及“解过头”的反向偏差。

    均值口径有两个死穴：大片已经解干净的区域会把残留稀释掉；解过头（发冷/
    淡粉）的像素又会和残留的正黄抵消。用户的判据是“一眼还看得见几处黄”，
    所以按连通块报，并把“满覆盖芯 / 半覆盖边”分开（同一份掩膜几何上拆开，
    不新增真值文件）：芯 = 4 邻域全在掩膜里，边 = 掩膜减芯。

    分母剔掉带内的墨迹：真值里的字本来就不黄（拍屏页字芯 B−R 4），反解把字
    当“黄”一起扣蓝之后，left15 反而因为“不黄了”而变好看——分母留着字，
    指标就在奖励把字扣蓝。字只按输入图判（比紧邻纸面暗 40 以上），看输出会
    让“改成什么样”决定自己算不算字；字被扣成什么样另外报 ink_bmr（输出 −
    输入的平均 B−R）。
    """
    if not mask.any():
        return {}
    a = rgb.astype(np.int16)
    b = out.astype(np.int16)
    def y(img):
        return (img[..., 0] + img[..., 1] - 2 * img[..., 2]).astype(np.float32)
    ring = wm._grow_mask(mask, 12) & ~wm._grow_mask(mask, 8)
    ybg = float(np.median(y(a)[ring])) if ring.any() else float(np.median(y(a)))
    resid = y(b) - ybg
    lum = (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2])
    lum_bg = float(np.median(lum[ring])) if ring.any() else float(np.median(lum))
    ink = mask & (lum < lum_bg - 40.0)
    body = mask & ~ink
    bmr = b[..., 2].astype(np.float32) - b[..., 0].astype(np.float32)
    bmr0 = a[..., 2].astype(np.float32) - a[..., 0].astype(np.float32)
    core = mask & ~wm._grow_mask(~mask, 1)
    edge = mask & ~core
    strong = mask & (resid > 10.0)
    n, big, total = _blob_areas(strong)
    share = total / max(int(mask.sum()), 1)
    def part(sel):
        sel = sel & body
        if not sel.any():
            return None
        return round(float((resid[sel] > 15.0).mean()), 4)
    return {
        "vis_n": n,
        "vis_max": big,
        "vis_area": round(share, 4),
        "left15": (round(float((resid[body] > 15.0).mean()), 4)
                   if body.any() else 0.0),
        "cold": round(float((resid[mask] < -6.0).mean()), 4),
        "ink_n": int(ink.sum()),
        "ink_bmr0": round(float(bmr0[ink].mean()), 1) if ink.any() else None,
        "ink_bmr": round(float(bmr[ink].mean()), 1) if ink.any() else None,
        "core15": part(core),
        "edge15": part(edge),
        "core_n": int(core.sum()),
        "edge_n": int(edge.sum()),
    }


def _load_case(case_dir):
    """读一个用例：图、真值、干净参考（可选）、meta。"""
    meta = {}
    if (case_dir / "meta.json").is_file():
        meta = json.loads((case_dir / "meta.json").read_text(encoding="utf-8"))
    rgb = _load(case_dir / "input.png")
    mask = (load_mask(case_dir / "mask.png")
            if (case_dir / "mask.png").is_file()
            else np.zeros(rgb.shape[:2], bool))
    clean = None
    if (case_dir / "clean.png").is_file():
        clean = _load(case_dir / "clean.png")
    return rgb, mask, clean, meta


def _box_from_meta(meta, width, height):
    """meta 里的框 → box_pixels 吃的 0~1 比例框；没声明就返回 None。

    框代表“用户拖的那一下”，不是检测器输出：真实用例里由真值外接框外扩容
    若干像素模拟，只用来定框位，处理时不能读真值。
    """
    box = meta.get("box")
    if not box or len(box) != 4:
        return None
    vals = [float(v) for v in box]
    if meta.get("box_unit", "frac") == "px":
        x0, y0, x1, y1 = vals
        return (x0 / width, y0 / height, x1 / width, y1 / height)
    return tuple(vals)


def _measure(case_dir, meta, rgb, mask, clean, out, status, detail,
             seconds, before_mb):
    """统一下指标：一键抠与框选两条线共用，口径必须一样才能互比。"""
    delta = np.abs(out.astype(np.int16) - rgb.astype(np.int16)).max(axis=2)
    changed = delta > 2
    grew = wm._grow_mask(mask, 8) if mask.any() else mask
    inside = float(changed[mask].mean()) if mask.any() else 0.0
    # 误伤只看“改得更远离干净图”的像素：屏摄图的座标偏移/陷波本来就要动
    # 全图（那是修复本身），拿“改了多少”当误伤会把它也算进去。
    if clean is not None:
        to_clean_before = np.abs(rgb.astype(np.int16)
                                 - clean.astype(np.int16)).max(axis=2)
        to_clean_after = np.abs(out.astype(np.int16)
                                - clean.astype(np.int16)).max(axis=2)
        hurt = changed & (to_clean_after > to_clean_before + 4)
    else:
        hurt = changed
    outside = float(hurt[~grew].mean()) if (~grew).any() else 0.0
    err_ratio = None
    if clean is not None and mask.any():
        before = float(np.abs(rgb[mask].astype(np.int16)
                              - clean[mask].astype(np.int16)).mean())
        after = float(np.abs(out[mask].astype(np.int16)
                             - clean[mask].astype(np.int16)).mean())
        err_ratio = after / before if before > 1e-6 else None
    honest = True
    if status in ("unchanged", "none", "rejected"):
        honest = bool(np.array_equal(out, rgb))
    vis = _residual_stats(rgb, out, mask)
    after_mb = _peak_mb()
    return {
        "case": case_dir.name,
        "kind": meta.get("kind", "?"),
        "tiled": bool(meta.get("tiled", False)),
        "status": status,
        "detail": detail,
        "err_ratio": None if err_ratio is None else round(err_ratio, 4),
        "hit": round(inside, 4),
        "damage": round(outside, 6),
        "fp": round(float(changed.mean()), 6) if not mask.any() else None,
        "honest": honest,
        **vis,
        "sec": round(seconds, 2),
        "mb": None if after_mb is None else round(after_mb - (before_mb or 0), 1),
    }


def evaluate(case_dir, sens=0.0):
    """一键抠：clean_light_watermark 整条流水线。"""
    case_dir = Path(case_dir)
    rgb, mask, clean, meta = _load_case(case_dir)
    before_mb = _peak_mb()
    started = time.perf_counter()
    try:
        out, status = wm.clean_light_watermark(rgb, sens=sens)
    except TypeError:      # 旧版本还没有灵敏度旋钮，用默认行为量
        out, status = wm.clean_light_watermark(rgb)
    seconds = time.perf_counter() - started
    return _measure(case_dir, meta, rgb, mask, clean, out, status.status,
                    status.detail, seconds, before_mb)


def evaluate_box(case_dir, sens=0.0):
    """框选路线：meta 声明了 box 才跑，量同一条真值上的 left15 / damage。

    这条线只活在探针里过一次：框选整条色带（detect_light_in_box → 整片剖解）
    的 left15 比一键抠低一个量级，但没有基准盯着，改动退化了也看不出来。
    走的调用与 GUI 手拖框完全一致（reconstruct_light），只是框来自 meta。
    """
    case_dir = Path(case_dir)
    rgb, mask, clean, meta = _load_case(case_dir)
    box = _box_from_meta(meta, rgb.shape[1], rgb.shape[0])
    if box is None:
        return None
    before_mb = _peak_mb()
    started = time.perf_counter()
    det = wm.detect_light_in_box(rgb, box, source="box", sens=sens)
    out, action, detail = wm.reconstruct_light(
        np.array(rgb, copy=True), box, det=det,
        allow_inpaint=bool(meta.get("box_inpaint", False)), sens=sens)
    seconds = time.perf_counter() - started
    row = _measure(case_dir, meta, rgb, mask, clean, out, f"box:{action}",
                   detail, seconds, before_mb)
    row["case"] = f"{case_dir.name}:box"
    return row


def warn_truth_drift(cases_dir):
    """真实样本目录若带 manifest.json，先核对本地素材有没有被动过。

    真值被改过时 hit / damage 与旧基线不可比，所以只提示、不拦下评测：
    合成样本目录本来就没有清单，manifest_drift 给空列表。
    """
    drift = manifest_drift(cases_dir)
    if not drift:
        return
    print("真值素材与清单不一致，本次 hit / damage 与旧基线不可比：")
    for msg in drift:
        print(f"  [!] {msg}")
    print("  确认是有意改动后运行 python tools/wm_truth.py --update 重写清单")


def _warm_model():
    """先加载一次 LaMa，别把 40 秒的会话初始化算到第一个白字用例头上。

    实测一次会话初始化 40 秒、一次推理 6 秒；不预热时这笔钱全记在排序上
    第一个用到模型的那一例（实测 photo_white_sky 64.6 秒），看报表的人会
    以为是这张图慢。没有模型时什么也不做。
    """
    try:
        import dedup_watermark_lama as lama
        if lama.available():
            lama.warmup()
    except Exception:
        pass


def _wrap_lama_tiles():
    """数每个用例跑了几块 LaMa tile；没装/没模型时返回 None。"""
    try:
        import dedup_watermark_lama as lama
        if not lama.available():
            return None
        orig = lama._run_tile
    except Exception:
        return None
    counter = {"n": 0}

    def counted(*args, **kwargs):
        counter["n"] += 1
        return orig(*args, **kwargs)

    lama._run_tile = counted
    return counter, orig


def run(cases_dir, sens=0.0):
    cases_dir = Path(cases_dir)
    rows = []
    _warm_model()
    wrapped = _wrap_lama_tiles()
    counter = wrapped[0] if wrapped else None
    try:
        for case in sorted(p for p in cases_dir.iterdir() if p.is_dir()):
            if not (case / "input.png").is_file():
                continue
            if counter is not None:
                counter["n"] = 0
            row = evaluate(case, sens=sens)
            if counter is not None:
                row["lama_tiles"] = counter["n"]
            rows.append(row)
            if counter is not None:
                counter["n"] = 0
            box_row = evaluate_box(case, sens=sens)
            if box_row is not None:
                if counter is not None:
                    box_row["lama_tiles"] = counter["n"]
                rows.append(box_row)
    finally:
        if wrapped:
            import dedup_watermark_lama as lama
            lama._run_tile = wrapped[1]
    return rows


def summarize(rows):
    out = {"n": len(rows), "fp_total": 0.0, "damage_max": 0.0,
           "hit_mean": 0.0, "err_mean": 0.0, "err_n": 0, "dishonest": 0,
           "sec_sum": 0.0, "left15_sum": 0.0, "left15_n": 0,
           "cold_sum": 0.0}
    for r in rows:
        if r.get("left15") is not None:
            out["left15_sum"] += r["left15"]
            out["cold_sum"] += r["cold"]
            out["left15_n"] += 1
        if r["fp"]:
            out["fp_total"] += r["fp"]
        out["damage_max"] = max(out["damage_max"], r["damage"])
        out["hit_mean"] += r["hit"]
        if r["err_ratio"] is not None:
            out["err_mean"] += r["err_ratio"]
            out["err_n"] += 1
        out["sec_sum"] += r["sec"]
        if not r["honest"]:
            out["dishonest"] += 1
    if out["err_n"]:
        out["err_mean"] = round(out["err_mean"] / out["err_n"], 4)
    out["hit_mean"] = round(out["hit_mean"] / max(out["n"], 1), 4)
    out["damage_max"] = round(out["damage_max"], 6)
    out["fp_total"] = round(out["fp_total"], 6)
    out["sec_sum"] = round(out["sec_sum"], 1)
    if out["left15_n"]:
        out["left15_mean"] = round(out["left15_sum"] / out["left15_n"], 4)
        out["cold_mean"] = round(out["cold_sum"] / out["left15_n"], 4)
    out.pop("left15_sum")
    out.pop("cold_sum")
    return out


def print_table(rows, summary):
    print(f"{'用例':<20}{'类':<8}{'状态':<13}{'err':>7}{'hit':>7}"
          f"{'damage':>9}{'fp':>9}{'残留块':>7}{'残留面':>8}{'黄>15':>7}"
          f"{'解冷':>7}{'字B-R':>9}{'芯/边':>11}{'tile':>5}{'秒':>6}  detail")
    for r in rows:
        err = "-" if r["err_ratio"] is None else f"{r['err_ratio']:.2f}"
        fp = "-" if r["fp"] is None else f"{r['fp']:.4f}"
        flag = "" if r["honest"] else "  <-- 状态与像素不符"
        if r.get("left15") is None:
            vis = f"{'-':>7}{'-':>8}{'-':>7}{'-':>7}{'-':>9}{'-':>11}"
        else:
            ce = f"{r['core15'] if r['core15'] is not None else '-'}/" \
                 f"{r['edge15'] if r['edge15'] is not None else '-'}"
            cast = ("-" if r.get("ink_bmr") is None
                    else f"{r['ink_bmr0']:.0f}->{r['ink_bmr']:.0f}")
            vis = (f"{r['vis_n']:>7}{r['vis_area']:>8.2f}{r['left15']:>7.2f}"
                   f"{r['cold']:>7.2f}{cast:>9}{ce:>11}")
        tile = r.get("lama_tiles")
        tile_s = "-" if tile is None else str(tile)
        print(f"{r['case']:<20}{r['kind']:<8}{r['status']:<13}{err:>7}"
              f"{r['hit']:>7.2f}{r['damage']:>9.4f}{fp:>9}{vis}{tile_s:>5}"
              f"{r['sec']:>6.1f}  {r['detail'][:34]}{flag}")
    print(f"\n合计 {summary['n']} 例：err 均值 {summary['err_mean']}"
          f"（{summary['err_n']} 例有真值）· hit 均值 {summary['hit_mean']}"
          f" · 最大误伤 {summary['damage_max']:.4f}"
          f" · 干净样本假阳性 {summary['fp_total']:.6f}"
          f" · 明显黄残留 {summary.get('left15_mean', '-')}"
          f" · 解冷 {summary.get('cold_mean', '-')}"
          f" · 状态不实 {summary['dishonest']} · 总耗时 {summary['sec_sum']}s")


def compare(rows, summary, baseline_path):
    base = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
    base_rows = {r["case"]: r for r in base.get("cases", [])}
    problems = []
    for r in rows:
        old = base_rows.get(r["case"])
        if not old:
            continue
        if (r["err_ratio"] is not None and old.get("err_ratio") is not None
                and r["err_ratio"] > old["err_ratio"] * 1.10 + 0.02):
            problems.append(f"{r['case']}: err {old['err_ratio']:.2f}"
                            f" -> {r['err_ratio']:.2f}")
        if r["hit"] < old["hit"] - 0.02:
            problems.append(f"{r['case']}: hit {old['hit']:.2f} -> {r['hit']:.2f}")
        if r["damage"] > old["damage"] * 1.5 + 0.002:
            problems.append(f"{r['case']}: damage {old['damage']:.4f}"
                            f" -> {r['damage']:.4f}")
        if old.get("fp") is not None and r.get("fp") is not None:
            if r["fp"] > 0.0 and r["fp"] > old["fp"] + 0.001:
                problems.append(f"{r['case']}: 干净样本出现假阳性 {r['fp']:.4f}")
        if r["honest"] is False:
            problems.append(f"{r['case']}: 报 unchanged 却改了像素")
        # 可见残留：块面积变大（多出新的黄斑）或“解冷/发粉”变多都算回归
        if old.get("vis_area") is not None and r.get("vis_area") is not None:
            if r["vis_area"] > old["vis_area"] * 1.25 + 0.02:
                problems.append(f"{r['case']}: 可见残留面积 {old['vis_area']:.2f}"
                                f" -> {r['vis_area']:.2f}")
        if old.get("left15") is not None and r.get("left15") is not None:
            if r["left15"] > old["left15"] + 0.03:
                problems.append(f"{r['case']}: 明显黄残留 {old['left15']:.2f}"
                                f" -> {r['left15']:.2f}")
        if old.get("cold") is not None and r.get("cold") is not None:
            if r["cold"] > old["cold"] + 0.02:
                problems.append(f"{r['case']}: 解冷/发粉 {old['cold']:.2f}"
                                f" -> {r['cold']:.2f}")
    if problems:
        print("\n相对基线变差：")
        for p in problems:
            print(f"  [!] {p}")
    else:
        print("\n相对基线：无回归")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description="去水印评测基准")
    parser.add_argument("cases", nargs="?", help="用例目录")
    parser.add_argument("--make-fixtures", metavar="DIR",
                        help="生成内置样本到该目录")
    parser.add_argument("--sens", type=float, default=0.0,
                        help="检出灵敏度 0~1（越大越激进）")
    parser.add_argument("--save", metavar="JSON", help="把这次结果存成基线")
    parser.add_argument("--baseline", metavar="JSON",
                        help="与基线比较，出现回归就以退出码 1 结束")
    args = parser.parse_args(argv)

    if args.make_fixtures:
        make_fixtures(args.make_fixtures)
        return 0
    if not args.cases:
        parser.print_help()
        return 2
    warn_truth_drift(args.cases)
    rows = run(args.cases, sens=args.sens)
    if not rows:
        print(f"{args.cases} 里没有找到用例（需要 <case>/input.png）")
        return 2
    summary = summarize(rows)
    print_table(rows, summary)
    problems = []
    if args.baseline:
        problems = compare(rows, summary, args.baseline)
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(json.dumps(
            {"summary": summary, "sens": args.sens, "cases": rows},
            ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\n已写入 {args.save}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
